#include <NvInfer.h>
#include <cuda_runtime.h>

#include <new>
#include <string>

namespace yolo_neck {
using namespace nvinfer1;

constexpr char kPlugin[] = "YoloResizeConcatHWC8";
constexpr char kVersion[] = "1";
constexpr int kChannels = 512;
// kHWC8 stores a pixel's 512 FP16 channels in 64 consecutive 16-byte words.
constexpr int kWords = kChannels / 8;

__global__ void resizeConcat(const uint4* __restrict__ coarse, const uint4* __restrict__ skip,
                             uint4* __restrict__ joined, int coarseWidth) {
    const int x = blockIdx.x % coarseWidth;
    const int y = blockIdx.x / coarseWidth;
    const int fineWidth = coarseWidth * 2;
    const int finePixel = (2 * y) * fineWidth + 2 * x;
    const int lane = threadIdx.x;
    if (lane < kWords) {
        const uint4 value = coarse[blockIdx.x * kWords + lane];
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            #pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const int pixel = finePixel + dy * fineWidth + dx;
                joined[pixel * (2 * kWords) + lane] = value;
            }
        }
    } else {
        const int word = lane - kWords;
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            #pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const int pixel = finePixel + dy * fineWidth + dx;
                joined[pixel * (2 * kWords) + kWords + word] = skip[pixel * kWords + word];
            }
        }
    }
}

bool validTensor(const PluginTensorDesc& tensor, int channels, int side) {
    const auto& d = tensor.dims;
    return tensor.type == DataType::kHALF && tensor.format == TensorFormat::kHWC8
        && d.nbDims == 4 && d.d[0] == 1 && d.d[1] == channels && d.d[2] == side && d.d[3] == side;
}

class ResizeConcat final : public IPluginV2DynamicExt {
public:
    const char* getPluginType() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType* types, int32_t) const noexcept override { return types[0]; }

    DimsExprs getOutputDimensions(int32_t, const DimsExprs* inputs, int32_t count, IExprBuilder& builder) noexcept override {
        if (count != 2 || inputs[0].nbDims != 4 || inputs[1].nbDims != 4) return {};
        DimsExprs joined = inputs[1];
        joined.d[1] = builder.operation(DimensionOperation::kSUM, *inputs[0].d[1], *inputs[1].d[1]);
        return joined;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t ins, int32_t outs) noexcept override {
        return ins == 2 && outs == 1 && pos >= 0 && pos < 3
            && desc[pos].format == TensorFormat::kHWC8 && desc[pos].type == DataType::kHALF;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* input,
                    void* const* output, void*, cudaStream_t stream) noexcept override {
        if (in[0].dims.nbDims != 4) return 1;
        const int side = in[0].dims.d[2];
        if ((side != 20 && side != 40) || !validTensor(in[0], kChannels, side)
                || !validTensor(in[1], kChannels, 2 * side) || !validTensor(out[0], 2 * kChannels, 2 * side)) return 1;
        resizeConcat<<<side * side, kWords * 2, 0, stream>>>(static_cast<const uint4*>(input[0]),
            static_cast<const uint4*>(input[1]), static_cast<uint4*>(output[0]), side);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }

    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void*) const noexcept override {}
    ResizeConcat* clone() const noexcept override {
        auto* copy = new (std::nothrow) ResizeConcat;
        if (copy) copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
};

class ResizeConcatCreator final : public IPluginCreator {
public:
    const char* getPluginName() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override {
        auto* plugin = new (std::nothrow) ResizeConcat;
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

REGISTER_TENSORRT_PLUGIN(ResizeConcatCreator);
} // namespace yolo_neck
