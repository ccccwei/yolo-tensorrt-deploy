#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <new>
#include <string>

namespace yolo_sppf {
using namespace nvinfer1;

constexpr char kPlugin[] = "YoloSppfHWC8";
constexpr char kVersion[] = "1";

struct alignas(8) Four {
    half2 lo, hi;
};

__device__ __forceinline__ Four maximum(Four x, Four y) {
    return {__hmax2(x.lo, y.lo), __hmax2(x.hi, y.hi)};
}

template<int stride>
__device__ __forceinline__ Four max5(const Four* p) {
    Four left = maximum(p[-2 * stride], p[-stride]);
    Four right = maximum(p[stride], p[2 * stride]);
    return maximum(maximum(left, right), *p);
}

// Experimental variant: change only the global load/store vector width.
__device__ __forceinline__ Four unpack(uint2 v) {
    Four f;
    memcpy(&f, &v, sizeof(f));
    return f;
}

__device__ __forceinline__ uint2 pack(Four f) {
    uint2 v;
    memcpy(&v, &f, sizeof(v));
    return v;
}

// Four channels per block. Each thread holds one of the 400 spatial positions.
// The 2-pixel halo on each side stays at -inf for all three iterations.
__global__ void sppf(const uint2* __restrict__ input, uint2* __restrict__ output) {
    __shared__ Four vertical[24 * 24];
    __shared__ Four horizontal[24 * 24];
    const int pixel = threadIdx.x;
    const int y = pixel / 20;
    const int x = pixel % 20;
    const int cell = (y + 2) * 24 + x + 2;
    const int group = blockIdx.x;
    const half2 low = __float2half2_rn(-CUDART_INF_F);
    if (pixel < 80) {
        const int row = pixel / 4;
        const int edge = pixel % 4;
        vertical[(row + 2) * 24 + edge + (edge >= 2 ? 20 : 0)] = {low, low};
        horizontal[(edge + (edge >= 2 ? 20 : 0)) * 24 + row + 2] = {low, low};
    }
    Four v = unpack(input[pixel * 64 + group]);
    vertical[cell] = v;
    output[pixel * 256 + group] = pack(v);
    #pragma unroll
    for (int stage = 1; stage <= 3; ++stage) {
        __syncthreads();
        horizontal[cell] = max5<1>(&vertical[cell]);
        __syncthreads();
        v = max5<24>(&horizontal[cell]);
        vertical[cell] = v;
        output[pixel * 256 + stage * 64 + group] = pack(v);
    }
}

constexpr int shapes[2][4] = {{1, 256, 20, 20}, {1, 1024, 20, 20}};

bool validTensor(int pos, const PluginTensorDesc& tensor) {
    if (tensor.type != DataType::kHALF || tensor.format != TensorFormat::kHWC8 || tensor.dims.nbDims != 4) return false;
    for (int i = 0; i < 4; ++i)
        if (tensor.dims.d[i] != shapes[pos][i]) return false;
    return true;
}

class Sppf final : public IPluginV2DynamicExt {
public:
    const char* getPluginType() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType* types, int32_t) const noexcept override { return types[0]; }

    DimsExprs getOutputDimensions(int32_t index, const DimsExprs*, int32_t count, IExprBuilder& builder) noexcept override {
        if (count != 1 || index != 0) return {};
        DimsExprs dims{};
        dims.nbDims = 4;
        for (int i = 0; i < 4; ++i) dims.d[i] = builder.constant(shapes[index + 1][i]);
        return dims;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t ins, int32_t outs) noexcept override {
        return ins == 1 && outs == 1 && pos >= 0 && pos < 2 && validTensor(pos, desc[pos]);
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* input,
                    void* const* output, void*, cudaStream_t stream) noexcept override {
        if (!validTensor(0, in[0]) || !validTensor(1, out[0])) return 1;
        sppf<<<64, 400, 0, stream>>>(static_cast<const uint2*>(input[0]), static_cast<uint2*>(output[0]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }

    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void*) const noexcept override {}
    Sppf* clone() const noexcept override {
        auto* copy = new (std::nothrow) Sppf;
        if (copy) copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
};

class SppfCreator final : public IPluginCreator {
public:
    const char* getPluginName() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override {
        auto* plugin = new (std::nothrow) Sppf;
        if (plugin) plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }
    IPluginV2* deserializePlugin(const char* name, const void*, size_t size) noexcept override {
        return size == 0 ? createPlugin(name, nullptr) : nullptr;
    }

private:
    std::string ns_;
    PluginFieldCollection fields_{0, nullptr};
};

REGISTER_TENSORRT_PLUGIN(SppfCreator);
} // namespace yolo_sppf
