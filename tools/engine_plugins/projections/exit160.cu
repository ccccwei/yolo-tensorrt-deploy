#include <NvInfer.h>
#include <new>
#include <string>

#include "gemm.cuh"
namespace yolo_exit {
using namespace projection;
template <int A, int B>
__device__ __forceinline__ void mul(U (&acc)[A / 16][B / 8][2], U x, U w, int wm, int wn) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int k = 0; k < 2; k++) {
        Frag a[A / 16], b[B / 16];
#pragma unroll
        for (int m = 0; m < A / 16; m++)
            a[m] = load(x + offset<32>(wm + m * 16 + lane % 16, 2 * k + lane / 16));
#pragma unroll
        for (int n = 0; n < B / 16; n++)
            b[n] = load(w + offset<32>(wn + n * 16 + lane % 8 + lane / 16 * 8, 2 * k + lane / 8 % 2));
#pragma unroll
        for (int m = 0; m < A / 16; m++) {
#pragma unroll
            for (int n = 0; n < B / 16; n++) {
                mma(a[m], b[n].x, b[n].y, acc[m][2 * n]);
                mma(a[m], b[n].z, b[n].w, acc[m][2 * n + 1]);
            }
        }
    }
}
template <int Rows, int NT, int Width>
__device__ __forceinline__ void prefetch(U out, const uint4 *x, int k) {
#pragma unroll
    for (int i = 0; i < Rows * 4; i += NT) {
        int t = i + threadIdx.x;
        if (t < Rows * 4)
            cp(out + offset<32>(t / 4, t % 4), x + t / 4 * (Width / 8) + k * 4 + t % 4);
    }
}
template <int M, int N, int WM, int WN, int Stages, int H, int DN> struct Plan {
    static constexpr int nt = M / WM * (N / WN) * 32;
    static constexpr int temp = (M + H) * H * 2, bytes = (M + N) * 64, feature = M * H * 2;
    static constexpr int total = (Stages - 1) * bytes + (temp > feature + bytes ? temp : feature + bytes);
    static constexpr int DM = M * H * 32 / nt / DN;
};
template <int M, int N, int WM, int WN, int Stages, int H, int DN>
__global__ void compute(const uint4 *__restrict__ x, const uint4 *__restrict__ a, const uint4 *__restrict__ b,
                        const uint4 *__restrict__ wi, const uint4 *__restrict__ w, uint4 *__restrict__ y) {
    using P = Plan<M, N, WM, WN, Stages, H, DN>;
    constexpr int nt = P::nt, DM = P::DM, dx = (H / DN), bytes = P::bytes;
    static_assert(DM % 16 == 0 && M % DM == 0 && H % DN == 0 && M * H == DM * DN * nt / 32);
    extern __shared__ uint4 smem[];
    const U sm = U(__cvta_generic_to_shared(smem));
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, r0 = blockIdx.x * M, c0 = blockIdx.y * N;
    const int dm = warp / dx * DM, dn = warp % dx * DN, wm = warp / (N / WN) * WM, wn = warp % (N / WN) * WN;
    const auto *ibias = reinterpret_cast<const half2 *>(wi + H * H / 8) + dn / 2 + lane % 4;
    const auto *bias = reinterpret_cast<const half2 *>(w + 3 * H * 4 * H / 8) + (wn + c0) / 2 + lane % 4;
    x += r0 * H / 4;
    a += r0 * (H / 16);
    b += r0 * (H / 16);
    w += c0 * (3 * H / 8);
    // The 64x64 inner projection temporarily borrows the second pipeline slot.
    const U scratch = sm + (Stages - 1) * bytes;
    const U mid = sm + Stages * bytes;
    auto tile = [&](int step) {
        U dest = sm + step % Stages * bytes;
        if (step < H / 16)
            prefetch<M, nt, H * 2>(dest, x, step);
        prefetch<N, nt, H * 3>(dest + M * 64, w, step);
    };
#pragma unroll
    for (int s = 0; s < H / 32; s++) {
        U addr = scratch + s * (M + H) * 64;
        prefetch<M, nt, H / 2>(addr, s < H / 64 ? a : b, s % (H / 64));
        prefetch<H, nt, H>(addr + M * 64, wi, s);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
    for (int s = 0; s < Stages - 1; s++) {
        tile(s);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    U inner[DM / 16][DN / 8][2] = {};
    // First outer tile loads while the warps reduce the two 32-channel arms.
    asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 1) : "memory");
    __syncthreads();
#pragma unroll
    for (int s = 0; s < H / 32; s++) {
        U addr = scratch + s * (M + H) * 64;
        mul<DM, DN>(inner, addr, addr + M * 64, dm, dn);
    }
    if constexpr (P::temp > bytes)
        __syncthreads();
#pragma unroll
    for (int n = 0; n < DN / 32; ++n) {
#pragma unroll
        for (int r = 0; r < DM / 8; r++) {
            U val[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                val[i] = activate(inner[r / 2][n * 4 + i][r % 2], ibias[n * 16 + i * 4]);
            const int row = dm + r * 8 + lane / 4;
            smem[(Stages * bytes + (dn / 32 + n) * M * 64 + offset<32>(row, lane % 4)) / 16] =
                make_uint4(val[0], val[1], val[2], val[3]);
        }
    }
    // Preserve the exact FP16 activation boundary. Process the 128 skip
    // channels first, then the two shared 32-channel groups.
    U acc[WM / 16][WN / 8][2] = {};
#pragma unroll
    for (int s = 0; s < 3 * H / 32; s++) {
        asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2) : "memory");
        __syncthreads();
        if (s + Stages - 1 < 3 * H / 32)
            tile(s + Stages - 1);
        asm volatile("cp.async.commit_group;" ::: "memory");
        U addr = sm + s % Stages * bytes;
        mul<WM, WN>(acc, s < H / 16 ? addr : mid + (s - H / 16) * M * 64, addr + M * 64, wm, wn);
    }
#pragma unroll
    for (int n = 0; n < WN / 32; n++) {
#pragma unroll
        for (int r = 0; r < WM / 8; r++) {
            U val[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                val[i] = activate(acc[r / 2][n * 4 + i][r % 2], bias[n * 16 + i * 4]);
            y[(r0 + wm + r * 8 + lane / 4) * (H / 2) + (wn + c0) / 8 + n * 4 + lane % 4] =
                make_uint4(val[0], val[1], val[2], val[3]);
        }
    }
}
using namespace nvinfer1;
constexpr char kPlugin[] = "YoloExit160";
constexpr char kVersion[] = "1";

bool valid(int pos, const PluginTensorDesc &t) {
    if (t.type != DataType::kHALF)
        return false;
    if (pos == 3 || pos == 4)
        return t.format == TensorFormat::kLINEAR && t.dims.nbDims == 1 &&
               t.dims.d[0] == (pos == 3 ? 4160 : 49408);
    return t.format == TensorFormat::kHWC8 && t.dims.nbDims == 4 && t.dims.d[0] == 1 &&
           t.dims.d[1] == (pos == 5   ? 256
                           : pos == 0 ? 128
                                      : 32) &&
           t.dims.d[2] == 160 && t.dims.d[3] == 160;
}
class Exit160 final : public IPluginV2DynamicExt {
  public:
    const char *getPluginType() const noexcept override { return kPlugin; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType *in, int32_t) const noexcept override { return in[0]; }
    DimsExprs getOutputDimensions(int32_t index, const DimsExprs *in, int32_t count,
                                  IExprBuilder &b) noexcept override {
        if (count != 5 || index != 0 || in[0].nbDims != 4)
            return {};
        auto result = in[0];
        result.d[1] = b.constant(256);
        return result;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc *d, int32_t ins,
                                   int32_t outs) noexcept override {
        return ins == 5 && outs == 1 && pos >= 0 && pos < 6 && valid(pos, d[pos]);
    }
    void configurePlugin(const DynamicPluginTensorDesc *, int32_t, const DynamicPluginTensorDesc *,
                         int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc *, int32_t, const PluginTensorDesc *,
                            int32_t) const noexcept override {
        return 0;
    }
    int32_t enqueue(const PluginTensorDesc *in, const PluginTensorDesc *out, const void *const *x,
                    void *const *y, void *, cudaStream_t stream) noexcept override {
        for (int i = 0; i < 5; ++i)
            if (!valid(i, in[i]))
                return 1;
        if (!valid(5, out[0]))
            return 1;
        using P = Plan<64, 256, 32, 64, 2, 64, 32>;
        static_assert(P::total == 49152 && P::nt == 256);
        compute<64, 256, 32, 64, 2, 64, 32><<<400, P::nt, P::total, stream>>>(
            static_cast<const uint4 *>(x[0]), static_cast<const uint4 *>(x[1]),
            static_cast<const uint4 *>(x[2]), static_cast<const uint4 *>(x[3]),
            static_cast<const uint4 *>(x[4]), static_cast<uint4 *>(y[0]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void *) const noexcept override {}
    Exit160 *clone() const noexcept override {
        auto *copy = new (std::nothrow) Exit160;
        if (copy)
            copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

  private:
    std::string ns_;
};
class Exit160Creator final : public IPluginCreator {
  public:
    const char *getPluginName() const noexcept override { return kPlugin; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection *getFieldNames() noexcept override { return &fields_; }
    IPluginV2 *createPlugin(const char *, const PluginFieldCollection *) noexcept override {
        auto *obj = new (std::nothrow) Exit160;
        if (obj)
            obj->setPluginNamespace(getPluginNamespace());
        return obj;
    }
    IPluginV2 *deserializePlugin(const char *name, const void *, size_t size) noexcept override {
        return size ? nullptr : createPlugin(name, nullptr);
    }

  private:
    std::string ns_;
    PluginFieldCollection fields_{0, nullptr};
};
REGISTER_TENSORRT_PLUGIN(Exit160Creator);
} // namespace yolo_exit
