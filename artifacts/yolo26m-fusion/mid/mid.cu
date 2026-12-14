#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <new>
#include <string>

// Experimental, fixed to the eight 80x80x64 convolutions in YOLO26m.
namespace yolo_mid {
using namespace nvinfer1;
constexpr char kPlugin[] = "YoloMid";
constexpr char kVersion[] = "1";

__device__ __forceinline__ half2 pairValue(unsigned bits) {
    half2 v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}
// The two original TensorRT tactics round at different boundaries.
// Conv+SiLU rounds the biased value to half. Conv+SiLU+Add keeps the
// bias sum in float and performs the residual addition in the final FMA.
template <bool Residual> __device__ __forceinline__ half activate(half v, half bias, half extra) {
    const float x = Residual ? __half2float(v) + __half2float(bias) : __half2float(__hadd(v, bias));
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    const float gate = fmaf(0.5f, t, 0.5f);
    return __float2half_rn(Residual ? fmaf(x, gate, __half2float(extra)) : x * gate);
}

__device__ __forceinline__ int slotOf(int x, int c) { return x * 8 + (c ^ (x & 7)); }

__device__ __forceinline__ void copy16(uint4 *dst, const uint4 *src, bool valid) {
    const unsigned address = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}

template <bool Residual, int X, int Y, int M, int N>
__global__ void mid(const uint4 *__restrict__ x, const uint4 *__restrict__ w, const uint4 *skip, uint4 *y) {
    // Warp covers an 8 x (M / 8) rectangle, outputting N channels.
    static_assert(X % 8 == 0 && 80 % X == 0 && 80 % Y == 0 && Y % (M / 8) == 0 && 64 % N == 0);
    constexpr int NT = X * Y / M * (64 / N) * 32;
    constexpr int pitch = (X + 2) * 8;
    __shared__ uint4 tile[(Y + 2) * pitch];
    const int tx = threadIdx.x, warp = tx / 32, lane = tx % 32;
    const int x0 = blockIdx.x * X, y0 = blockIdx.y * Y;
    const int wx = warp / (64 / N) % (X / 8) * 8, wy = warp / (64 / N) / (X / 8) * (M / 8);
    const int wn = warp % (64 / N) * N;
    const int row = lane / 4, col = lane % 4;
    const int base = ((y0 + wy) * 80 + x0 + wx + row) * 8 + wn / 8 + col;
#pragma unroll
    for (int i = 0; i < X * 8 * (Y + 2); i += NT) {
        int t = i + tx, sx = t / 8 % X, sy = t / (X * 8), c = t % 8;
        if (t < X * 8 * (Y + 2)) {
            int iy = y0 + sy - 1;
            bool valid = unsigned(iy) < 80;
            copy16(tile + sy * pitch + slotOf(sx + 1, c), x + (valid ? ((iy * 80 + x0 + sx) * 8 + c) : 0),
                   valid);
        }
    }
#pragma unroll
    for (int i = 0; i < (Y + 2) * 16; i += NT) {
        int t = i + tx;
        if (t < (Y + 2) * 16) {
            int sx = (t / 8 % 2) * (X + 1), sy = t / 16, c = t % 8;
            int ix = x0 + sx - 1, iy = y0 + sy - 1;
            bool valid = unsigned(ix) < 80 && unsigned(iy) < 80;
            copy16(tile + sy * pitch + slotOf(sx, c), x + (valid ? ((iy * 80 + ix) * 8 + c) : 0), valid);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    unsigned acc[M / 16][N / 8][2] = {};
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int step = 0; step < 18; ++step) {
        // The original tactic reduces all nine taps of the first 32
        // channels before moving on to the last 32 channels.
        int tap = step % 9, block = step / 9;
        uint4 b[N / 8];
#pragma unroll
        for (int n = 0; n < N / 8; ++n)
            b[n] = w[(((tap * 2 + block) * 8 + wn / 8 + n) * 32) + lane];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int m = 0; m < M / 16; ++m) {
                const int p = (wy + m * 2 + tap / 3 + (lane / 8) % 2) * pitch +
                              slotOf(wx + lane % 8 + tap % 3, block * 4 + k * 2 + lane / 16);
                const auto addr = unsigned(__cvta_generic_to_shared(tile + p));
                unsigned a[4];
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                    : "r"(addr)
                    : "memory");
#pragma unroll
                for (int n = 0; n < N / 8; ++n) {
                    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                        : "+r"(acc[m][n][0]), "+r"(acc[m][n][1])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(k ? b[n].z : b[n].x),
                          "r"(k ? b[n].w : b[n].y));
                }
            }
        }
    }
    const auto *bias = reinterpret_cast<const half2 *>(w + 4608);
#pragma unroll
    for (int n = 0; n < N / 32; n++) {
#pragma unroll
        for (int r = 0; r < M / 8; ++r) {
            auto idx = base + r * 640 + n * 4;
            uint4 extra = Residual ? skip[idx] : make_uint4(0, 0, 0, 0);
            uint4 out;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                half2 v = pairValue(acc[r / 2][n * 4 + q][r % 2]),
                      shift = bias[wn / 2 + n * 16 + q * 4 + col];
                half2 add = pairValue(reinterpret_cast<unsigned *>(&extra)[q]);
                half2 val = __halves2half2(activate<Residual>(v.x, shift.x, add.x),
                                           activate<Residual>(v.y, shift.y, add.y));
                memcpy(reinterpret_cast<unsigned *>(&out) + q, &val, 4);
            }
            y[idx] = out;
        }
    }
}

class Mid final : public IPluginV2DynamicExt {
public:
    const char *getPluginType() const noexcept override { return kPlugin; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType *types, int32_t) const noexcept override {
        return types[0];
    }

    DimsExprs getOutputDimensions(int32_t index, const DimsExprs *inputs, int32_t count,
                                  IExprBuilder &) noexcept override {
        if (index != 0 || (count != 2 && count != 3) || inputs[0].nbDims != 4 || inputs[1].nbDims != 1)
            return {};
        return inputs[0];
    }
    static bool feature(const PluginTensorDesc &t) noexcept {
        const auto &d = t.dims;
        return t.type == DataType::kHALF && t.format == TensorFormat::kHWC8 && d.nbDims == 4 && d.d[0] == 1 &&
               d.d[1] == 64 && d.d[2] == 80 && d.d[3] == 80;
    }
    static bool packed(const PluginTensorDesc &t) noexcept {
        return t.type == DataType::kHALF && t.format == TensorFormat::kLINEAR && t.dims.nbDims == 1 &&
               t.dims.d[0] == 36928;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc *desc, int32_t ins,
                                   int32_t outs) noexcept override {
        if ((ins != 2 && ins != 3) || outs != 1 || pos < 0 || pos > ins)
            return false;
        return pos == 1 ? packed(desc[pos]) : feature(desc[pos]);
    }
    void configurePlugin(const DynamicPluginTensorDesc *, int32_t ins, const DynamicPluginTensorDesc *,
                         int32_t) noexcept override {
        inputs_ = ins;
    }
    size_t getWorkspaceSize(const PluginTensorDesc *, int32_t, const PluginTensorDesc *,
                            int32_t) const noexcept override {
        return 0;
    }
    int32_t enqueue(const PluginTensorDesc *in, const PluginTensorDesc *out, const void *const *input,
                    void *const *output, void *, cudaStream_t stream) noexcept override {
        if (!feature(in[0]) || !packed(in[1]) || !feature(out[0]))
            return 1;
        auto x = static_cast<const uint4 *>(input[0]);
        auto w = static_cast<const uint4 *>(input[1]);
        auto y = static_cast<uint4 *>(output[0]);
        if (inputs_ == 2)
            mid<false, 16, 16, 32, 32><<<dim3(5, 5), 512, 0, stream>>>(x, w, nullptr, y);
        else if (inputs_ == 3 && feature(in[2]))
            mid<true, 16, 8, 32, 32>
                <<<dim3(5, 10), 256, 0, stream>>>(x, w, static_cast<const uint4 *>(input[2]), y);
        else
            return 1;
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    explicit Mid(int32_t inputs = 0) : inputs_(inputs) {}
    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return sizeof(inputs_); }
    void serialize(void *buffer) const noexcept override { memcpy(buffer, &inputs_, sizeof(inputs_)); }
    Mid *clone() const noexcept override {
        auto *copy = new (std::nothrow) Mid(inputs_);
        if (copy)
            copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
    int32_t inputs_;
};

class MidCreator final : public IPluginCreator {
public:
    const char *getPluginName() const noexcept override { return kPlugin; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection *getFieldNames() noexcept override { return &fields_; }
    IPluginV2 *createPlugin(const char *, const PluginFieldCollection *) noexcept override {
        auto *plugin = new (std::nothrow) Mid;
        if (plugin)
            plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }
    IPluginV2 *deserializePlugin(const char *, const void *data, size_t size) noexcept override {
        int32_t ins = 0;
        if (!data || size != sizeof(ins))
            return nullptr;
        memcpy(&ins, data, size);
        if (ins != 2 && ins != 3)
            return nullptr;
        auto *plugin = new (std::nothrow) Mid(ins);
        if (plugin)
            plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }

private:
    std::string ns_;
    PluginFieldCollection fields_{0, nullptr};
};

REGISTER_TENSORRT_PLUGIN(MidCreator);
} // namespace yolo_mid
