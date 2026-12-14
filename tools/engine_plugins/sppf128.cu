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

// Four half2s per global access. Two adjacent lanes fill one 32-byte sector.
// BLOCK_GROUPS=1 is an alternate build that uses more and smaller CTAs.
#ifndef BLOCK_GROUPS
#define BLOCK_GROUPS 2
#endif
constexpr int lanes = BLOCK_GROUPS;
static_assert(lanes == 1 || lanes == 2);

struct alignas(16) Eight {
    half2 a, b, c, d;
};

__device__ __forceinline__ Eight maximum(Eight x, Eight y) {
    return {__hmax2(x.a, y.a), __hmax2(x.b, y.b), __hmax2(x.c, y.c), __hmax2(x.d, y.d)};
}

template<int stride>
__device__ __forceinline__ Eight max5(const Eight* p, Eight center) {
    Eight left = maximum(p[-2 * stride], p[-stride]);
    Eight right = maximum(p[stride], p[2 * stride]);
    return maximum(maximum(left, right), center);
}

__device__ __forceinline__ Eight unpack(uint4 v) {
    Eight f;
    memcpy(&f, &v, sizeof(f));
    return f;
}

__device__ __forceinline__ uint4 pack(Eight f) {
    uint4 v;
    memcpy(&v, &f, sizeof(v));
    return v;
}

// One spatial position per group of lanes. Retain the center in registers.
__global__ void sppf(const uint4* __restrict__ input, uint4* __restrict__ output) {
    __shared__ Eight vertical[24 * 24 * lanes];
    __shared__ Eight horizontal[24 * 24 * lanes];
    const int lane = threadIdx.x % lanes;
    const int pixel = threadIdx.x / lanes;
    const int y = pixel / 20;
    const int x = pixel % 20;
    const int cell = ((y + 2) * 24 + x + 2) * lanes + lane;
    const int group = blockIdx.x * lanes + lane;
    const Eight raw = unpack(input[pixel * 32 + group]);
    const half2 low = __float2half2_rn(-CUDART_INF_F);
    if (pixel < 80) {
        const int row = pixel / 4;
        const int edge = pixel % 4;
        vertical[((row + 2) * 24 + edge + (edge >= 2 ? 20 : 0)) * lanes + lane] = {low, low, low, low};
        horizontal[((edge + (edge >= 2 ? 20 : 0)) * 24 + row + 2) * lanes + lane] = {low, low, low, low};
    }
    Eight v = raw;
    vertical[cell] = v;
    output[pixel * 128 + group] = pack(v);
    #pragma unroll
    for (int stage = 1; stage <= 3; ++stage) {
        __syncthreads();
        const Eight h = max5<lanes>(&vertical[cell], v);
        horizontal[cell] = h;
        __syncthreads();
        v = max5<24 * lanes>(&horizontal[cell], h);
        if (stage != 3) vertical[cell] = v;
        output[pixel * 128 + stage * 32 + group] = pack(v);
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
        sppf<<<32 / lanes, 400 * lanes, 0, stream>>>(static_cast<const uint4*>(input[0]), static_cast<uint4*>(output[0]));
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
