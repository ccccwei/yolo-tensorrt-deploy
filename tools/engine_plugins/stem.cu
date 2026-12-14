#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <new>
#include <string>

namespace yolo_stem {
using namespace nvinfer1;

constexpr char kPlugin[] = "YoloRgbStem";
constexpr char kVersion[] = "1";

__device__ unsigned asBits(half2 v) {
    unsigned result;
    memcpy(&result, &v, sizeof(result));
    return result;
}

__device__ half2 asHalf2(unsigned v) {
    half2 result;
    memcpy(&result, &v, sizeof(result));
    return result;
}

__device__ half activate(half value) {
    const float x = __half2float(value);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return __float2half_rn(x * (0.5f * t + 0.5f));
}

// One warp computes 16 consecutive spatial positions and all 64 channels.
// In each group of four kernel positions, the Tensor Core processes RG
// before B0. Preserve the accumulation order of the original HWC4 tactic.
__global__ void rgbStem(const float* __restrict__ x, const uint2* __restrict__ weights,
                        half* __restrict__ output) {
    __shared__ __align__(16) half2 staged[4][16][36];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int pair = lane % 4;
    const int row = lane / 4;
    const int base = (blockIdx.x * 4 + warp) * 16;
    unsigned acc[8][2] = {};
    #pragma unroll
    for (int group = 0; group < 3; ++group) {
        const int tap = group * 4 + pair;
        const int y = (base / 320) * 2 - 1 + tap / 3;
        half2 pixels[4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int col = (base % 320 + row + i * 8) * 2 - 1 + tap % 3;
            const int index = y * 640 + col;
            half2 rg = __float2half2_rn(0.f);
            half2 blue = rg;
            if (tap < 9 && y >= 0 && col >= 0) {
                rg = __floats2half2_rn(x[index], x[index + 409600]);
                blue = __floats2half2_rn(x[index + 819200], 0.f);
            }
            pixels[i] = rg;
            pixels[2 + i] = blue;
        }
        #pragma unroll
        for (int block = 0; block < 8; ++block) {
            const uint2 w = weights[(group * 8 + block) * 32 + lane];
            asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                : "+r"(acc[block][0]), "+r"(acc[block][1])
                : "r"(asBits(pixels[0])), "r"(asBits(pixels[1])),
                  "r"(asBits(pixels[2])), "r"(asBits(pixels[3])),
                  "r"(w.x), "r"(w.y));
        }
    }
    const auto* bias = reinterpret_cast<const half2*>(weights + 768);
    #pragma unroll
    for (int block = 0; block < 8; ++block) {
        const int c = block * 4 + pair;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const half2 value = __hadd2(asHalf2(acc[block][i]), bias[c]);
            staged[warp][row + i * 8][c] = __halves2half2(activate(value.x), activate(value.y));
        }
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int pixel = lane / 8 + i * 4;
        reinterpret_cast<uint4*>(output)[base * 8 + i * 32 + lane] =
            reinterpret_cast<uint4*>(staged[warp][pixel])[lane % 8];
    }
}

class RgbStem final : public IPluginV2DynamicExt {
public:
    const char* getPluginType() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType*, int32_t) const noexcept override { return DataType::kHALF; }

    DimsExprs getOutputDimensions(int32_t index, const DimsExprs* inputs, int32_t count,
                                 IExprBuilder& builder) noexcept override {
        if (index != 0 || count != 2 || inputs[0].nbDims != 4 || inputs[1].nbDims != 1) return {};
        DimsExprs result = inputs[0];
        result.d[1] = builder.constant(64);
        result.d[2] = builder.constant(320);
        result.d[3] = builder.constant(320);
        return result;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t ins, int32_t outs) noexcept override {
        if (ins != 2 || outs != 1 || pos < 0 || pos > 2) return false;
        const auto& t = desc[pos];
        const auto& dims = t.dims;
        if (pos == 0) return t.type == DataType::kFLOAT && t.format == TensorFormat::kLINEAR
            && dims.nbDims == 4 && dims.d[0] == 1 && dims.d[1] == 3 && dims.d[2] == 640 && dims.d[3] == 640;
        if (t.type != DataType::kHALF) return false;
        if (pos == 1) return t.format == TensorFormat::kLINEAR && dims.nbDims == 1 && dims.d[0] == 3136;
        return t.format == TensorFormat::kHWC8;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* input,
                    void* const* output, void*, cudaStream_t stream) noexcept override {
        const auto& x = in[0].dims;
        const auto& w = in[1].dims;
        const auto& y = out[0].dims;
        if (x.nbDims != 4 || x.d[0] != 1 || x.d[1] != 3 || x.d[2] != 640 || x.d[3] != 640
            || w.nbDims != 1 || w.d[0] != 3136 || y.nbDims != 4 || y.d[0] != 1
            || y.d[1] != 64 || y.d[2] != 320 || y.d[3] != 320) return 1;
        rgbStem<<<1600, 128, 0, stream>>>(static_cast<const float*>(input[0]),
            static_cast<const uint2*>(input[1]), static_cast<half*>(output[0]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }

    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void*) const noexcept override {}
    RgbStem* clone() const noexcept override {
        auto* copy = new (std::nothrow) RgbStem;
        if (copy) copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
};

class RgbStemCreator final : public IPluginCreator {
public:
    const char* getPluginName() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override {
        auto* plugin = new (std::nothrow) RgbStem;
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

REGISTER_TENSORRT_PLUGIN(RgbStemCreator);
} // namespace yolo_stem
