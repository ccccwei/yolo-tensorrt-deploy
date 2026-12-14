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

// A block computes one or more 2x2 spatial tiles, with consecutive channels
// mapped to consecutive threads. Overlap between the 4 neighborhoods is reused.
template<int C, int S>
__global__ void depthwise(const half* __restrict__ x, const half* __restrict__ coeff, half* out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = index % C;
    const int tile = index / C;
    const int y = tile / (S / 2) * 2;
    const int col = tile % (S / 2) * 2;
    float values[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int iy = y + h - 1;
            const int ix = col + w - 1;
            const bool valid = static_cast<unsigned>(iy) < S && static_cast<unsigned>(ix) < S;
            values[h][w] = valid ? __half2float(x[(iy * S + ix) * C + c]) : 0.0f;
        }
    }
    float sums[2][2] = {};
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const float weight = __half2float(coeff[((k % 3) * 3 + k / 3) * C + c]);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int w = 0; w < 2; ++w)
                sums[h][w] = fmaf(values[h + k % 3][w + k / 3], weight, sums[h][w]);
        }
    }
    const float bias = __half2float(coeff[9 * C + c]);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int w = 0; w < 2; ++w)
            out[((y + h) * S + col + w) * C + c] = activate(sums[h][w], bias);
    }
}

template<int C, int S>
void launch(const void* const* input, void* output, cudaStream_t stream) {
    constexpr int threads = 128;
    constexpr int blocks = (C * S * S) / (4 * threads);
    depthwise<C,S><<<blocks,threads,0,stream>>>(static_cast<const half*>(input[0]),
        static_cast<const half*>(input[1]), static_cast<half*>(output));
}

class DwSilu final : public IPluginV2DynamicExt {
public:
    const char* getPluginType() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType* types, int32_t) const noexcept override { return types[0]; }

    DimsExprs getOutputDimensions(int32_t, const DimsExprs* inputs, int32_t, IExprBuilder&) noexcept override {
        return inputs[0];
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t ins, int32_t outs) noexcept override {
        if (ins != 2 || outs != 1 || pos < 0 || pos > 2) return false;
        const auto& t = desc[pos];
        if (t.type != DataType::kHALF) return false;
        if (pos == 1) return t.format == TensorFormat::kLINEAR;
        return t.format == TensorFormat::kHWC8;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* input,
                    void* const* output, void*, cudaStream_t stream) noexcept override {
        const Dims& dims = in[0].dims;
        if (dims.nbDims != 4 || dims.d[0] != 1 || dims.d[2] != dims.d[3]) return 1;
        const int c = dims.d[1], side = dims.d[2];
        if (in[1].dims.nbDims != 2 || in[1].dims.d[0] != 10 || in[1].dims.d[1] != c) return 1;
        if (c == 256 && side == 80) launch<256,80>(input, output[0], stream);
        else if (c == 256 && side == 40) launch<256,40>(input, output[0], stream);
        else if (c == 512 && side == 40) launch<512,40>(input, output[0], stream);
        else if (c == 256 && side == 20) launch<256,20>(input, output[0], stream);
        else if (c == 512 && side == 20) launch<512,20>(input, output[0], stream);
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
