#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <new>
#include <string>

namespace yolo_pair {
using namespace nvinfer1;

constexpr char kPlugin[] = "YoloC3kPair";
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

// Each warp computes a spatial tile and 64 output channels. The first
// half of the input belongs to the bypass and need not be loaded at all.
template<int C, int S, int Rows = S == 20 ? 16 : 32>
__global__ void pairProjection(const unsigned* __restrict__ x, const uint2* __restrict__ w,
                               half2* first, half2* second) {
    constexpr int tiles = Rows / 16;
    constexpr int outputs = C / 2;
    constexpr int spatialTiles = S * S / Rows;
    static_assert(S * S % Rows == 0);
    const int warp = threadIdx.x / 32;
    const int id = blockIdx.x * 4 + warp;
    if (id >= spatialTiles * (C / 64)) return;
    const int base = (id % spatialTiles) * Rows;
    const int channel = (id / spatialTiles) * 64;
    const int lane = threadIdx.x % 32;
    const int row = lane / 4;
    const int pair = lane % 4;
    unsigned acc[tiles][8][2] = {};
    #pragma unroll 4
    for (int k = 0; k < C / 16; ++k) {
        unsigned a[tiles][4];
        #pragma unroll
        for (int m = 0; m < tiles; ++m) {
            const auto* p = x + (base + row + m * 16) * C + C / 2 + k * 8 + pair;
            a[m][0] = p[0];
            a[m][1] = p[8 * C];
            a[m][2] = p[4];
            a[m][3] = p[8 * C + 4];
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const uint2 b = w[((channel / 8 + n) * (C / 16) + k) * 32 + lane];
            #pragma unroll
            for (int m = 0; m < tiles; ++m) {
                asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                    : "+r"(acc[m][n][0]), "+r"(acc[m][n][1])
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                      "r"(b.x), "r"(b.y));
            }
        }
    }
    const auto* bias = reinterpret_cast<const half2*>(w + C * C / 4);
    __shared__ __align__(16) half2 staged[4][Rows][36];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int c = n * 4 + pair;
        const half2 b = bias[channel / 2 + c];
        #pragma unroll
        for (int i = 0; i < tiles * 2; ++i) {
            const half2 value = __hadd2(asHalf2(acc[i / 2][n][i % 2]), b);
            staged[warp][row + i * 8][c] = __halves2half2(activate(value.x), activate(value.y));
        }
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < Rows / 4; ++i) {
        const int pixel = lane / 8 + i * 4;
        const int col = channel + (lane % 8) * 8;
        half2* out = col < outputs ? first : second;
        reinterpret_cast<uint4*>(out)[(base + pixel) * (outputs / 8) + col % outputs / 8] =
            reinterpret_cast<uint4*>(staged[warp][pixel])[lane % 8];
    }
}

template<int C, int S>
void launch(const void* const* input, void* const* output, cudaStream_t stream) {
    constexpr int warps = (S*S / (S == 20 ? 16 : 32)) * (C / 64);
    pairProjection<C, S><<<(warps + 3) / 4, 128, 0, stream>>>(
        static_cast<const unsigned*>(input[0]), static_cast<const uint2*>(input[1]),
        static_cast<half2*>(output[0]), static_cast<half2*>(output[1]));
}

bool validShape(int c, int s) {
    return (c == 64 && s == 160) || (c == 128 && s == 80) || (c == 256 && (s == 40 || s == 20));
}

class C3kPair final : public IPluginV2DynamicExt {
public:
    const char* getPluginType() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 2; }
    DataType getOutputDataType(int32_t, const DataType*, int32_t) const noexcept override { return DataType::kHALF; }
    DimsExprs getOutputDimensions(int32_t index, const DimsExprs* inputs, int32_t count,
                                 IExprBuilder& builder) noexcept override {
        if (index < 0 || index >= 2 || count != 2 || inputs[0].nbDims != 4 || inputs[1].nbDims != 2) return {};
        DimsExprs result = inputs[0];
        result.d[1] = builder.operation(DimensionOperation::kFLOOR_DIV, *inputs[0].d[1], *builder.constant(4));
        return result;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t ins, int32_t outs) noexcept override {
        if (ins != 2 || outs != 2 || pos < 0 || pos >= 4) return false;
        const auto& t = desc[pos];
        if (t.type != DataType::kHALF || desc[0].dims.nbDims != 4) return false;
        const int c = desc[0].dims.d[1] / 2;
        const int s = desc[0].dims.d[2];
        const auto& d = t.dims;
        if (!validShape(c, s)) return false;
        if (pos == 1) return t.format == TensorFormat::kLINEAR && d.nbDims == 2 && d.d[0] == c + 1 && d.d[1] == c;
        return t.format == TensorFormat::kHWC8 && d.nbDims == 4 && d.d[0] == 1 && d.d[1] == (pos == 0 ? c * 2 : c / 2)
            && d.d[2] == s && d.d[3] == s;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* input,
                    void* const* output, void*, cudaStream_t stream) noexcept override {
        const PluginTensorDesc all[] = {in[0], in[1], out[0], out[1]};
        for (int i = 0; i < 4; ++i)
            if (!supportsFormatCombination(i, all, 2, 2)) return 1;
        const int side = in[0].dims.d[2];
        if (side == 160) launch<64, 160>(input, output, stream);
        else if (side == 80) launch<128, 80>(input, output, stream);
        else if (side == 40) launch<256, 40>(input, output, stream);
        else if (side == 20) launch<256, 20>(input, output, stream);
        else return 1;
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }

    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void*) const noexcept override {}
    C3kPair* clone() const noexcept override {
        auto* copy = new (std::nothrow) C3kPair;
        if (copy) copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
};

class C3kPairCreator final : public IPluginCreator {
public:
    const char* getPluginName() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override {
        auto* plugin = new (std::nothrow) C3kPair;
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

REGISTER_TENSORRT_PLUGIN(C3kPairCreator);
} // namespace yolo_pair
