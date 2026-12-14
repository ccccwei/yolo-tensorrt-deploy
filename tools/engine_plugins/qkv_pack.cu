#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <new>
#include <string>

namespace yolo_attention {
using namespace nvinfer1;

constexpr char kPlugin[] = "YoloQkvPackHWC8";
constexpr char kVersion[] = "1";
// One 32-channel tile belongs entirely to Q, K, or one half of V.
__global__ void pack(const half* __restrict__ input, half* q, half* k, half* v, half* spatial) {
    __shared__ half tile[32][34];
    const int lane = threadIdx.x;
    const int channel = blockIdx.x * 32;
    const int pixel = blockIdx.y * 32;
    const int head = channel / 128;
    const int part = channel % 128;
    #pragma unroll
    for (int i = threadIdx.y; i < 32; i += 8) {
        const int row = pixel + i;
        if (row < 400) {
            half value = input[row * 512 + channel + lane];
            if (part == 0) value = __hmul(value, __float2half_rn(0.1767766922712326f));
            if (part >= 64) spatial[row * 256 + head * 64 + part - 64 + lane] = value;
            tile[i][lane] = value;
        }
    }
    __syncthreads();
    if (pixel + lane >= 400) return;
    half* dst = part == 0 ? q : (part == 32 ? k : v);
    const int start = part < 64 ? head * 32 : head * 64 + part - 64;
    #pragma unroll
    for (int i = threadIdx.y; i < 32; i += 8)
        dst[(start + i) * 400 + pixel + lane] = tile[lane][i];
}

// Descriptor 0 is the input. Descriptors 1–4 are scaled Q, K, V and the spatial V branch.
constexpr int shapes[5][4] = {
    {1, 512, 20, 20}, {1, 4, 32, 400}, {1, 4, 32, 400}, {1, 4, 64, 400}, {1, 256, 20, 20}
};

bool validTensor(int pos, const PluginTensorDesc& tensor) {
    const auto format = (pos == 0 || pos == 4) ? TensorFormat::kHWC8 : TensorFormat::kLINEAR;
    if (tensor.type != DataType::kHALF || tensor.format != format || tensor.dims.nbDims != 4) return false;
    for (int i = 0; i < 4; ++i)
        if (tensor.dims.d[i] != shapes[pos][i]) return false;
    return true;
}

class QkvPack final : public IPluginV2DynamicExt {
public:
    const char* getPluginType() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 4; }
    DataType getOutputDataType(int32_t, const DataType* types, int32_t) const noexcept override { return types[0]; }

    DimsExprs getOutputDimensions(int32_t index, const DimsExprs*, int32_t count, IExprBuilder& builder) noexcept override {
        if (count != 1 || index < 0 || index >= 4) return {};
        DimsExprs dims{};
        dims.nbDims = 4;
        for (int i = 0; i < 4; ++i) dims.d[i] = builder.constant(shapes[index + 1][i]);
        return dims;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t ins, int32_t outs) noexcept override {
        return ins == 1 && outs == 4 && pos >= 0 && pos < 5 && validTensor(pos, desc[pos]);
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* input,
                    void* const* output, void*, cudaStream_t stream) noexcept override {
        if (!validTensor(0, in[0])) return 1;
        for (int i = 0; i < 4; ++i)
            if (!validTensor(i + 1, out[i])) return 1;
        pack<<<dim3(16, 13), dim3(32, 8), 0, stream>>>(static_cast<const half*>(input[0]),
            static_cast<half*>(output[0]), static_cast<half*>(output[1]),
            static_cast<half*>(output[2]), static_cast<half*>(output[3]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }

    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void*) const noexcept override {}
    QkvPack* clone() const noexcept override {
        auto* copy = new (std::nothrow) QkvPack;
        if (copy) copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
};

class QkvPackCreator final : public IPluginCreator {
public:
    const char* getPluginName() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override {
        auto* plugin = new (std::nothrow) QkvPack;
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

REGISTER_TENSORRT_PLUGIN(QkvPackCreator);
} // namespace yolo_attention
