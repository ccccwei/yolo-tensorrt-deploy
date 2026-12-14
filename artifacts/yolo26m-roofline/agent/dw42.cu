#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <new>
#include <string>

namespace yolo_depthwise {
using namespace nvinfer1;

constexpr char kPlugin[] = "YoloDwSilu";
constexpr char kVersion[] = "1";

// Preserve the rounding boundary between the original convolution and SiLU.
__device__ __forceinline__ half activate(float accumulator, float bias) {
    const float x = __half2float(__float2half_rn(accumulator + bias));
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return __float2half_rn(x * fmaf(0.5f, t, 0.5f));
}

// Double the height of tiles for the 80x80 predictions. Preserve the order
// of nine FMAs per scalar and both rounding steps at the SiLU boundary.
template<int S> constexpr int rows = S == 80 ? 4 : 2;
template<int C, int S>
__global__ void depthwise(const half2* __restrict__ x, const half2* __restrict__ coeff, half2* out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int stride = C / 2;
    const int c = index % stride;
    const int tile = index / stride;
    const int y = tile / (S / 2) * rows<S>;
    const int col = tile % (S / 2) * 2;
    float2 values[rows<S> + 2][4];
    #pragma unroll
    for (int h = 0; h < rows<S> + 2; ++h) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int iy = y + h - 1;
            const int ix = col + w - 1;
            const bool valid = static_cast<unsigned>(iy) < S && static_cast<unsigned>(ix) < S;
            values[h][w] = valid ? __half22float2(x[(iy * S + ix) * stride + c]) : make_float2(0, 0);
        }
    }
    float2 sums[rows<S>][2] = {};
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const float2 weight = __half22float2(coeff[k * stride + c]);
        #pragma unroll
        for (int h = 0; h < rows<S>; ++h) {
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                const float2 value = values[h + k / 3][w + k % 3];
                sums[h][w].x = fmaf(value.x, weight.x, sums[h][w].x);
                sums[h][w].y = fmaf(value.y, weight.y, sums[h][w].y);
            }
        }
    }
    const float2 bias = __half22float2(coeff[9 * stride + c]);
    #pragma unroll
    for (int h = 0; h < rows<S>; ++h) {
        #pragma unroll
        for (int w = 0; w < 2; ++w)
            out[((y + h) * S + col + w) * stride + c] = __halves2half2(
                activate(sums[h][w].x, bias.x), activate(sums[h][w].y, bias.y));
    }
}

template<int C, int S>
void launch(const void* const* input, void* output, cudaStream_t stream) {
    constexpr int threads = 128;
    constexpr int blocks = (C * S * S) / (4 * rows<S> * threads);
    static_assert((C * S * S) % (4 * rows<S> * threads) == 0);
    depthwise<C, S><<<blocks, threads, 0, stream>>>(static_cast<const half2*>(input[0]),
        static_cast<const half2*>(input[1]), static_cast<half2*>(output));
}

class DwSilu final : public IPluginV2DynamicExt {
public:
    const char* getPluginType() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType* types, int32_t) const noexcept override { return types[0]; }

    DimsExprs getOutputDimensions(int32_t index, const DimsExprs* inputs, int32_t count, IExprBuilder&) noexcept override {
        if (index != 0 || count != 2 || inputs[0].nbDims != 4 || inputs[1].nbDims != 2) return {};
        return inputs[0];
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t ins, int32_t outs) noexcept override {
        if (ins != 2 || outs != 1 || pos < 0 || pos > 2) return false;
        const auto& t = desc[pos];
        if (t.type != DataType::kHALF) return false;
        const auto& dims = t.dims;
        if (pos == 1) {
            return t.format == TensorFormat::kLINEAR && dims.nbDims == 2
                && dims.d[0] == 10 && dims.d[1] == desc[0].dims.d[1];
        }
        if (t.format != TensorFormat::kHWC8 || dims.nbDims != 4 || dims.d[0] != 1 || dims.d[2] != dims.d[3])
            return false;
        const int channels = dims.d[1], side = dims.d[2];
        return (channels == 256 && side == 80)
            || ((channels == 256 || channels == 512) && (side == 20 || side == 40));
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* input,
                    void* const* output, void*, cudaStream_t stream) noexcept override {
        if (out[0].dims.nbDims != 4) return 1;
        const Dims& dims = in[0].dims;
        if (dims.nbDims != 4 || dims.d[0] != 1 || dims.d[2] != dims.d[3]) return 1;
        for (int i = 0; i < 4; ++i)
            if (dims.d[i] != out[0].dims.d[i]) return 1;
        const int c = dims.d[1], side = dims.d[2];
        if (in[1].dims.nbDims != 2 || in[1].dims.d[0] != 10 || in[1].dims.d[1] != c) return 1;
        if (c == 256 && side == 80) launch<256, 80>(input, output[0], stream);
        else if (c == 256 && side == 40) launch<256, 40>(input, output[0], stream);
        else if (c == 512 && side == 40) launch<512, 40>(input, output[0], stream);
        else if (c == 256 && side == 20) launch<256, 20>(input, output[0], stream);
        else if (c == 512 && side == 20) launch<512, 20>(input, output[0], stream);
        else return 1;
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }

    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void*) const noexcept override {}
    DwSilu* clone() const noexcept override {
        auto* copy = new (std::nothrow) DwSilu;
        if (copy) copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
};

class DwSiluCreator final : public IPluginCreator {
public:
    const char* getPluginName() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override {
        auto* plugin = new (std::nothrow) DwSilu;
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

REGISTER_TENSORRT_PLUGIN(DwSiluCreator);
} // namespace yolo_depthwise
