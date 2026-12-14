#include <math_constants.h>
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <new>
#include <string>

namespace yolo_softmax {
using namespace nvinfer1;

constexpr char kPlugin[] = "YoloSoftmax400";
constexpr char kVersion[] = "1";
// Each warp owns one 400-element attention row. The first 144 columns
// have a partner 256 columns away in the reference's 256-thread CTA.
// Preserve the original floating-point reduction topology including the
// sequential sum of eight 32-lane subgroups. Only numerators round to half.
__global__ void soft(const half *__restrict__ scores, half *__restrict__ weights) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    scores += row * 400;
    weights += row * 400;
    float values[13];
    float maximum = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        const int index = i * 32 + lane;
        values[i] = index < 400 ? __half2float(scores[index]) : -CUDART_INF_F;
        maximum = fmaxf(maximum, values[i]);
    }
#pragma unroll
    for (int stride = 1; stride < 32; stride *= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, stride));
#pragma unroll
    for (int i = 0; i < 13; ++i)
        values[i] = __expf(values[i] - maximum);
    float parts[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        parts[i] = i < 5 ? values[i] + values[i + 8] : values[i];
#pragma unroll
    for (int stride = 1; stride < 32; stride *= 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            parts[i] += __shfl_xor_sync(0xffffffffu, parts[i], stride);
    }
    float sum = parts[0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
        sum += parts[i];
    float inverse;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inverse) : "f"(sum));
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        const int index = i * 32 + lane;
        if (index < 400)
            weights[index] = __float2half_rn(__half2float(__float2half_rn(values[i])) * inverse);
    }
}

constexpr int shape[] = {1, 4, 400, 400};
bool validTensor(const PluginTensorDesc &t) {
    if (t.type != DataType::kHALF || t.format != TensorFormat::kLINEAR || t.dims.nbDims != 4)
        return false;
    for (int i = 0; i < 4; ++i)
        if (t.dims.d[i] != shape[i])
            return false;
    return true;
}
class Softmax400 final : public IPluginV2DynamicExt {
public:
    const char *getPluginType() const noexcept override { return kPlugin; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType *types, int32_t) const noexcept override {
        return types[0];
    }

    DimsExprs getOutputDimensions(int32_t index, const DimsExprs *, int32_t count,
                                  IExprBuilder &builder) noexcept override {
        if (count != 1 || index < 0 || index >= 1)
            return {};
        DimsExprs dims{};
        dims.nbDims = 4;
        for (int i = 0; i < 4; ++i)
            dims.d[i] = builder.constant(shape[i]);
        return dims;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc *desc, int32_t ins,
                                   int32_t outs) noexcept override {
        return ins == 1 && outs == 1 && pos >= 0 && pos < 2 && validTensor(desc[pos]);
    }
    void configurePlugin(const DynamicPluginTensorDesc *, int32_t, const DynamicPluginTensorDesc *,
                         int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc *, int32_t, const PluginTensorDesc *,
                            int32_t) const noexcept override {
        return 0;
    }
    int32_t enqueue(const PluginTensorDesc *in, const PluginTensorDesc *out, const void *const *input,
                    void *const *output, void *, cudaStream_t stream) noexcept override {
        if (!validTensor(in[0]) || !validTensor(out[0]))
            return 1;
        soft<<<800, 64, 0, stream>>>(static_cast<const half *>(input[0]), static_cast<half *>(output[0]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }

    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void *) const noexcept override {}
    Softmax400 *clone() const noexcept override {
        auto *copy = new (std::nothrow) Softmax400;
        if (copy)
            copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
};

class Softmax400Creator final : public IPluginCreator {
public:
    const char *getPluginName() const noexcept override { return kPlugin; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection *getFieldNames() noexcept override { return &fields_; }
    IPluginV2 *createPlugin(const char *, const PluginFieldCollection *) noexcept override {
        auto *plugin = new (std::nothrow) Softmax400;
        if (plugin)
            plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }
    IPluginV2 *deserializePlugin(const char *name, const void *, size_t size) noexcept override {
        return size == 0 ? createPlugin(name, nullptr) : nullptr;
    }

private:
    std::string ns_;
    PluginFieldCollection fields_{0, nullptr};
};

REGISTER_TENSORRT_PLUGIN(Softmax400Creator);
} // namespace yolo_softmax
