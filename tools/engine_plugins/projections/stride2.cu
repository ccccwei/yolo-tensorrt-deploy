#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstring>

// Specialized SM86 HWC8 stride-2 3x3 FP16 64->128 convolution.
// weights [3,3,128,64], followed by [128] bias, all FP16.
// Interleave the output channels of both tensors within each group of
// 32: src=32*group+8*lane+2*mma+half, dst=32*group+8*mma+2*lane+half.
namespace k2direct {
using U = unsigned;

__device__ __forceinline__ half act(half h) {
    float x = __half2float(h), t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return __float2half_rn(x * fmaf(0.5f, t, 0.5f));
}

__device__ __forceinline__ U smem(const uint4 *ptr) { return static_cast<U>(__cvta_generic_to_shared(ptr)); }
__device__ __forceinline__ int index(int row, int vec) { return row * 8 + (vec ^ (row & 7)); }

template <int M, int N, int Threads>
__device__ __forceinline__ void fetch(const uint4 *__restrict__ x, const uint4 *__restrict__ w, uint4 *stage,
                                      int tap, int ox, int oy, int oc) {
    const int c = threadIdx.x % 8, row = threadIdx.x / 8;
#pragma unroll
    for (int i = 0; i < M * 8 / Threads; ++i) {
        int r = row + i * Threads / 8;
        int iy = (oy + r / 16) * 2 - 1 + tap / 3, ix = (ox + r % 16) * 2 - 1 + tap % 3;
        bool ok = ix >= 0 && iy >= 0;
        int src = ok ? ((iy * 320 + ix) * 8 + c) : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem(stage + index(r, c))),
                     "l"(x + src), "r"(ok ? 16 : 0));
    }
#pragma unroll
    for (int i = 0; i < N * 8 / Threads; ++i) {
        int r = row + i * Threads / 8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem(stage + M * 8 + index(r, c))),
                     "l"(w + (tap * 128 + oc + r) * 8 + c));
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void load4(const uint4 *base, int row0, int k, U (&x)[4]) {
    const int lane = threadIdx.x & 31;
    U addr = smem(base + index(row0 + lane % 16, k * 2 + lane / 16));
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3])
        : "r"(addr));
}

template <int M, int N, int WM, int WN, int Stages, int Order>
__global__ void stride2(const uint4 *__restrict__ x, const uint4 *__restrict__ w, uint4 *__restrict__ y) {
    constexpr int threads = (M / WM) * (N / WN) * 32;
    constexpr int len = (M + N) * 8;
    constexpr int mt = WM / 16, nt = WN / 8;
    static_assert((M * 8) % threads == 0 && (N * 8) % threads == 0);
    static_assert((M / 16) * (160 / (M / 16)) == 160);
    static_assert(WN % 32 == 0);
    extern __shared__ uint4 scratch[];
    const int tx = threadIdx.x, lane = tx % 32, warp = tx / 32;
    const int ox = blockIdx.x * 16, oy = blockIdx.y * (M / 16), oc = blockIdx.z * N;
    const int wy = warp / (N / WN) * WM, wx = warp % (N / WN) * WN;
    const auto *bias = reinterpret_cast<const half2 *>(w + 9 * 128 * 8) + (oc + wx) / 2 + lane % 4;
    U acc[mt][nt][2] = {};
#pragma unroll
    for (int i = 0; i < Stages - 1; ++i) {
        const int tap = Order == 0 ? i : (i % 3) * 3 + i / 3;
        fetch<M, N, threads>(x, w, scratch + i * len, tap, ox, oy, oc);
    }
#pragma unroll
    for (int step = 0; step < 9; ++step) {
        // Barrier also releases the previous tile, allowing a future
        // asynchronous fetch to reuse that buffer without a second barrier.
        if (Stages == 2 || step == 8)
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        const int next = step + Stages - 1;
        if (next < 9) {
            int tap = Order == 0 ? next : (next % 3) * 3 + next / 3;
            fetch<M, N, threads>(x, w, scratch + (next % Stages) * len, tap, ox, oy, oc);
        }
        const uint4 *stage = scratch + (step % Stages) * len;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            U a[mt][4], b[nt / 2][4];
#pragma unroll
            for (int m = 0; m < mt; ++m)
                load4(stage, wy + 16 * m, k, a[m]);
#pragma unroll
            for (int j = 0; j < nt / 2; ++j)
                load4(stage + M * 8, wx + 16 * j, k, b[j]);
#pragma unroll
            for (int m = 0; m < mt; ++m) {
#pragma unroll
                for (int n = 0; n < nt; ++n) {
                    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                        : "+r"(acc[m][n][0]), "+r"(acc[m][n][1])
                        : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), "r"(b[n / 2][n % 2]),
                          "r"(b[n / 2][(n % 2) + 2]));
                }
            }
        }
    }
#pragma unroll
    for (int n = 0; n < WN / 32; ++n) {
        half2 shift[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            shift[i] = bias[n * 16 + i * 4];
#pragma unroll
        for (int r = 0; r < 2 * mt; ++r) {
            U vec[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                half2 v;
                memcpy(&v, &acc[r / 2][4 * n + i][r % 2], sizeof(v));
                v = __hadd2(v, shift[i]);
                v = __halves2half2(act(v.x), act(v.y));
                memcpy(&vec[i], &v, sizeof(v));
            }
            int p = wy + 8 * r + lane / 4;
            y[((oy + p / 16) * 160 + ox + p % 16) * 16 + (oc + wx) / 8 + 4 * n + lane % 4] =
                make_uint4(vec[0], vec[1], vec[2], vec[3]);
        }
    }
}
template <int M, int N, int WM, int WN, int Stages, int Order = 0>
int launch(const void *a, const void *w, void *y, cudaStream_t stream) {
    constexpr int bytes = (M + N) * 128 * Stages;
    constexpr int threads = (M / WM) * (N / WN) * 32;
    if constexpr (bytes > 48 * 1024) {
        static const auto status = cudaFuncSetAttribute(stride2<M, N, WM, WN, Stages, Order>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (status != cudaSuccess)
            return status;
    }
    stride2<M, N, WM, WN, Stages, Order><<<dim3(10, 160 / (M / 16), 128 / N), threads, bytes, stream>>>(
        static_cast<const uint4 *>(a), static_cast<const uint4 *>(w), static_cast<uint4 *>(y));
    return cudaPeekAtLastError();
}
} // namespace k2direct

extern "C" int run_k2(const void *x, const void *coeff, void *y, cudaStream_t stream, int mode) {
    using namespace k2direct;
    switch (mode) {
    case 0:
        return launch<128, 128, 32, 64, 2>(x, coeff, y, stream);
#ifdef YOLO_PROJECTION_SWEEP
    case 1:
        return launch<128, 128, 64, 64, 3>(x, coeff, y, stream);
    case 2:
        return launch<128, 64, 64, 32, 2>(x, coeff, y, stream);
    case 3:
        return launch<64, 128, 32, 64, 2>(x, coeff, y, stream);
    case 4:
        return launch<128, 128, 64, 64, 2>(x, coeff, y, stream);
    case 5:
        return launch<128, 128, 32, 64, 3>(x, coeff, y, stream);
    case 6:
        return launch<128, 128, 64, 32, 3>(x, coeff, y, stream);
    case 7:
        return launch<128, 128, 64, 32, 2>(x, coeff, y, stream);
    case 8:
        return launch<128, 64, 64, 64, 3>(x, coeff, y, stream);
    case 9:
        return launch<64, 128, 64, 64, 3>(x, coeff, y, stream);
#endif
    default:
        return cudaErrorInvalidValue;
    }
}
