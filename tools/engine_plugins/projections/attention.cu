#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstring>
#include <new>
#include <string>

namespace attention_grid {
// The residual is linear [256,400], the spatial branch and output use HWC8.
// Preserve the FP16 FMA sequence, then add the residual and lastly the bias.
template <int C>
__global__ void positional(const half2 *__restrict__ x, const half2 *__restrict__ coeff,
                           const half2 *__restrict__ skip, half2 *__restrict__ y) {
    // A block covers 4x4 pixels by C channels. The extra half2 per row
    // offsets successive channel pairs in the shared-memory bank map.
    static_assert(C > 0 && 256 % C == 0);
    __shared__ half2 trans[C][8 + 1];
    const int tx = threadIdx.x;
    const int x0 = blockIdx.x * 4, y0 = blockIdx.y * 4, c0 = blockIdx.z * C;
    // Each lane loads four adjacent linear residuals for each of two rows.
    // The filter loop below instead uses adjacent lanes for channel pairs.
    const int sc = tx / 2, sh = (tx % 2) * 2;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int ix = (c0 + sc) * 200 + (y0 + sh + h) * 10 + x0 / 2;
        uint2 pair = reinterpret_cast<const uint2 *>(skip)[ix / 2];
        memcpy(&trans[sc][(sh + h) * 2], &pair.x, sizeof(pair.x));
        memcpy(&trans[sc][(sh + h) * 2 + 1], &pair.y, sizeof(pair.y));
    }
    const int c = tx % (C / 2), t = tx / (C / 2);
    const int py = y0 + t / 2 * 2, px = x0 + t % 2 * 2;
    const int ch = c0 / 2 + c;
    half2 values[4][4];
#pragma unroll
    for (int h = 0; h < 4; h++) {
#pragma unroll
        for (int w = 0; w < 4; w++) {
            const int iy = py + h - 1, ix = px + w - 1;
            values[h][w] =
                unsigned(iy) < 20 && unsigned(ix) < 20 ? x[(iy * 20 + ix) * 128 + ch] : __float2half2_rn(0);
        }
    }
    half2 sums[2][2] = {};
#pragma unroll
    for (int k = 0; k < 9; k++) {
        half2 weight = coeff[k * 128 + ch];
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int w = 0; w < 2; w++)
                sums[h][w] = __hfma2(values[h + k / 3][w + k % 3], weight, sums[h][w]);
        }
    }
    const half2 bias = coeff[9 * 128 + ch];
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int i = (t / 2 * 2 + h) * 2 + t % 2;
        half2 a = trans[2 * c][i], b = trans[2 * c + 1][i];
        const int pos = ((py + h) * 20 + px) * 128 + ch;
        y[pos] = __hadd2(__hadd2(sums[h][0], __lows2half2(a, b)), bias);
        y[pos + 128] = __hadd2(__hadd2(sums[h][1], __highs2half2(a, b)), bias);
    }
}

using namespace nvinfer1;
enum Kind { Pe, Slice, Join512, Join768 };
template <Kind K>
constexpr const char *kPluginName = K == Pe        ? "YoloPeAdd20"
                                    : K == Slice   ? "YoloAttentionSlice"
                                    : K == Join512 ? "YoloAttentionJoin512"
                                                   : "YoloAttentionJoin768";
constexpr char kVersion[] = "1";

// Slice returns the upper 256 channels. Both exit forms reread the
// original 512-channel tensor and append the transformed branch.
__global__ void slice(const uint4 *__restrict__ x, uint4 *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = x[(i / 32) * 64 + 32 + i % 32];
}
template <int Groups>
__global__ void join(const uint4 *__restrict__ x, const uint4 *__restrict__ z, uint4 *y) {
    static_assert(Groups == 2 || Groups == 3);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int pixel = i / (Groups * 32), c = i % (Groups * 32);
    y[i] = c < (Groups - 1) * 32 ? x[pixel * 64 + c] : z[pixel * 32 + c % 32];
}
bool image(const PluginTensorDesc &d, int c, TensorFormat fmt = TensorFormat::kHWC8) {
    return d.type == DataType::kHALF && d.format == fmt && d.dims.nbDims == 4 && d.dims.d[0] == 1 &&
           d.dims.d[1] == c && d.dims.d[2] == 20 && d.dims.d[3] == 20;
}
template <Kind K> class Grid final : public IPluginV2DynamicExt {
    static constexpr int inputs = K == Pe ? 3 : K == Slice ? 1 : 2;
    static constexpr int channels = K == Join512 ? 512 : K == Join768 ? 768 : 256;
    static bool valid(int pos, const PluginTensorDesc &t) {
        if (pos == inputs)
            return image(t, channels);
        if (pos == 0)
            return image(t, K == Pe ? 256 : 512);
        if constexpr (K == Pe) {
            if (pos == 1)
                return t.type == DataType::kHALF && t.format == TensorFormat::kLINEAR && t.dims.nbDims == 2 &&
                       t.dims.d[0] == 10 && t.dims.d[1] == 256;
            return image(t, 256, TensorFormat::kLINEAR);
        }
        return image(t, 256);
    }

public:
    const char *getPluginType() const noexcept override { return kPluginName<K>; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType *types, int32_t) const noexcept override {
        return types[0];
    }
    DimsExprs getOutputDimensions(int32_t index, const DimsExprs *in, int32_t count,
                                  IExprBuilder &b) noexcept override {
        if (index || count != inputs || in[0].nbDims != 4)
            return {};
        auto result = in[0];
        result.d[1] = b.constant(channels);
        return result;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc *d, int32_t ins,
                                   int32_t outs) noexcept override {
        return ins == inputs && outs == 1 && pos >= 0 && pos <= inputs && valid(pos, d[pos]);
    }
    void configurePlugin(const DynamicPluginTensorDesc *, int32_t, const DynamicPluginTensorDesc *,
                         int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc *, int32_t, const PluginTensorDesc *,
                            int32_t) const noexcept override {
        return 0;
    }
    int32_t enqueue(const PluginTensorDesc *in, const PluginTensorDesc *out, const void *const *x,
                    void *const *y, void *, cudaStream_t stream) noexcept override {
        for (int i = 0; i < inputs; i++)
            if (!valid(i, in[i]))
                return 1;
        if (!valid(inputs, out[0]))
            return 1;
        if constexpr (K == Pe)
            positional<32><<<dim3(5, 5, 8), 64, 0, stream>>>(
                static_cast<const half2 *>(x[0]), static_cast<const half2 *>(x[1]),
                static_cast<const half2 *>(x[2]), static_cast<half2 *>(y[0]));
        else if constexpr (K == Slice)
            slice<<<100, 128, 0, stream>>>(static_cast<const uint4 *>(x[0]), static_cast<uint4 *>(y[0]));
        else
            join<channels / 256><<<100 * (channels / 256), 128, 0, stream>>>(static_cast<const uint4 *>(x[0]),
                                                                             static_cast<const uint4 *>(x[1]),
                                                                             static_cast<uint4 *>(y[0]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }

    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void *) const noexcept override {}
    Grid<K> *clone() const noexcept override {
        auto *copy = new (std::nothrow) Grid<K>;
        if (copy)
            copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
};

template <Kind K> class GridCreator final : public IPluginCreator {
public:
    const char *getPluginName() const noexcept override { return kPluginName<K>; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection *getFieldNames() noexcept override { return &fields_; }
    IPluginV2 *createPlugin(const char *, const PluginFieldCollection *) noexcept override {
        auto *plugin = new (std::nothrow) Grid<K>;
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

using PeCreator = GridCreator<Pe>;
REGISTER_TENSORRT_PLUGIN(PeCreator);
using SliceCreator = GridCreator<Slice>;
REGISTER_TENSORRT_PLUGIN(SliceCreator);
using Join512Creator = GridCreator<Join512>;
REGISTER_TENSORRT_PLUGIN(Join512Creator);
using Join768Creator = GridCreator<Join768>;
REGISTER_TENSORRT_PLUGIN(Join768Creator);
} // namespace attention_grid
