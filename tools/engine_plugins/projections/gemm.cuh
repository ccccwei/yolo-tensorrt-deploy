#pragma once
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace projection {
using U = unsigned;
struct Frag {
    U x, y, z, w;
};
__device__ __forceinline__ void cp(U dest, const uint4 *ptr) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(dest), "l"(ptr) : "memory");
}
__device__ __forceinline__ Frag load(U addr) {
    Frag a;
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
        : "r"(addr)
        : "memory");
    return a;
}
__device__ __forceinline__ void mma(const Frag &a, U b0, U b1, U *c) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ half act(half v) {
    float x = __half2float(v), t;
    asm("tanh.approx.f32 %0,%1;" : "=f"(t) : "f"(0.5f * x));
    return __float2half_rn(x * fmaf(.5f, t, .5f));
}
__device__ __forceinline__ U activate(U x, half2 bias) {
    half2 v;
    memcpy(&v, &x, 4);
    v = __hadd2(v, bias);
    v = __halves2half2(act(v.x), act(v.y));
    memcpy(&x, &v, 4);
    return x;
}
template <int K> __device__ __forceinline__ int offset(int row, int col) {
    constexpr int words = K / 8;
    return (row * words + (col ^ ((row / (8 / words)) & (words - 1)))) * 16;
}
template <int Rows, int K, int NT, int I>
__device__ __forceinline__ void input(U addr, const uint4 *x, int step) {
    static_assert(Rows * (K / 8) % NT == 0);
#pragma unroll
    for (int n = 0; n < Rows * (K / 8) / NT; ++n) {
        const int id = n * NT + threadIdx.x;
        int row = id / (K / 8), col = id % (K / 8);
        cp(addr + offset<K>(row, col), x + row * (I / 8) + step * (K / 8) + col);
    }
}
// Both neck joins are nearest-neighbor expansions by 2 in each axis.
// Rows in each warp are ordered by subpixel, then by low-resolution site.
template <int Side> __device__ __forceinline__ int expanded(int row) {
    const int src = (row / 64) * 16 + row % 16;
    const int sub = (row / 16) % 4;
    return (src / Side * 2 + sub / 2) * (Side * 2) + src % Side * 2 + sub % 2;
}

// I/O are channels. BM x BN is the CTA tile, WM x WN the warp tile.
// K is a reduction step and S is the number of shared-memory stages.
// Split specifies the channel boundary between two physical input buffers.
template <int I, int O, int BM, int BN, int WM, int WN, int K, int S, int Split = 0, bool Dual = false>
__global__ void gemm(const uint4 *__restrict__ x, const uint4 *__restrict__ w, uint4 *y, const uint4 *other,
                     uint4 *second) {
    constexpr int M = WM / 16, N = WN / 16, nt = 32 * (BM / WM) * (BN / WN), bytes = (BM + BN) * K * 2,
                  steps = I / K;
    static_assert(I % K == 0 && O % BN == 0 && 6400 % BM == 0 && WN % 32 == 0 && S >= 2 && S <= steps);
    extern __shared__ uint4 ring[];
    const U sm = U(__cvta_generic_to_shared(ring));
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int wm = warp / (BN / WN) * WM, wn = warp % (BN / WN) * WN;
    const int r0 = blockIdx.x * BM, c0 = blockIdx.y * BN;
    const auto *bias = reinterpret_cast<const half2 *>(w + I * O / 8) + ((c0 + wn) / 2) + lane % 4;
    U acc[M][N * 2][2] = {};
    constexpr bool neck = I == 1024;
    static_assert(!neck || (WM == 64 && Split == 512));
    // At 40x40 a 128-row tile has 64 unused rows in the last CTA.
    // Clamp those reads to valid sites, then suppress their global stores.
    // Never skip the cooperative loads or barriers for a partial CTA.
    constexpr bool paddedNeck = neck && O == 512 && 1600 % BM != 0;
    constexpr bool pad40 = I == 768 && 1600 % BM != 0;
    // Dual reads only the non-zero half of a widened convolution.
    if constexpr (neck)
        x += r0 / 4 * 64;
    else if constexpr (Dual)
        x += r0 * (2 * I / 8) + I / 8;
    else
        x += r0 * ((Split ? Split : I) / 8);
    if constexpr (Split && !neck)
        other += r0 * ((I - Split) / 8);
    auto copyA = [&](U a, int step) {
        if constexpr (neck) {
            if (step * K < 512) {
#pragma unroll
                for (int j = 0; j < (BM / 4 * (K / 8) + nt - 1) / nt; ++j) {
                    int i = j * nt + threadIdx.x;
                    if (i < BM / 4 * (K / 8)) {
                        int row = i / (K / 8), col = i % (K / 8);
                        // x already points at this CTA's first coarse site.
                        const int site = paddedNeck && r0 / 4 + row >= 400 ? 0 : row;
                        cp(a + offset<K>(row, col), x + site * 64 + step * (K / 8) + col);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < BM * (K / 8) / nt; ++j) {
                    int i = j * nt + threadIdx.x;
                    int row = i / (K / 8), col = i % (K / 8);
                    const int site = paddedNeck && r0 + row >= 1600 ? 0 : r0 + row;
                    cp(a + offset<K>(row, col),
                       other + expanded<O == 512 ? 20 : 40>(site) * 64 + (step - 512 / K) * (K / 8) + col);
                }
            }
        } else if constexpr (Dual)
            input<BM, K, nt, 2 * I>(a, x, step);
        else if constexpr (Split) {
            if constexpr (pad40) {
                static_assert(BM * (K / 8) % nt == 0);
#pragma unroll
                for (int j = 0; j < BM * (K / 8) / nt; ++j) {
                    const int id = j * nt + threadIdx.x, row = id / (K / 8), col = id % (K / 8);
                    const int valid = r0 + row < 1600 ? row : 0;
                    const auto *ptr = step * K < Split
                                          ? x + valid * (Split / 8) + step * (K / 8)
                                          : other + valid * ((I - Split) / 8) + (step - Split / K) * (K / 8);
                    cp(a + offset<K>(row, col), ptr + col);
                }
            } else if (step * K < Split)
                input<BM, K, nt, Split>(a, x, step);
            else
                input<BM, K, nt, I - Split>(a, other, step - Split / K);
        } else
            input<BM, K, nt, I>(a, x, step);
    };
    w += c0 * (I / 8);
#pragma unroll
    for (int s = 0; s < S - 1; s++) {
        copyA(sm + s * bytes, s);
        input<BN, K, nt, I>(sm + s * bytes + BM * K * 2, w, s);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
#pragma unroll
    for (int s = 0; s < steps; ++s) {
        constexpr int look = S - 1;
        asm volatile("cp.async.wait_group %0;" ::"n"(S - 2) : "memory");
        __syncthreads();
        if (s + look < steps) {
            const U dst = sm + ((s + look) % S) * bytes;
            copyA(dst, s + look);
            input<BN, K, nt, I>(dst + BM * K * 2, w, s + look);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        const U src = sm + (s % S) * bytes;
        // The original reduction processes the upsampled half FIRST.
        // Preserve that half-precision accumulator verbatim at the boundary.
        if (neck && s * K == 512) {
#pragma unroll
            for (int m = 1; m < M; ++m) {
#pragma unroll
                for (int n = 0; n < N * 2; ++n) {
                    acc[m][n][0] = acc[0][n][0];
                    acc[m][n][1] = acc[0][n][1];
                }
            }
        }
        const bool coarse = neck && s * K < 512;
#pragma unroll
        for (int k = 0; k < K / 16; ++k) {
            Frag a[M], b[N];
#pragma unroll
            for (int m = 0; m < M; m++)
                if (!coarse || !m)
                    a[m] =
                        load(src + offset<K>((coarse ? wm / 4 : wm + m * 16) + lane % 16, 2 * k + lane / 16));
#pragma unroll
            for (int n = 0; n < N; n++)
                b[n] = load(src + BM * K * 2 +
                            offset<K>(wn + n * 16 + lane % 8 + (lane / 16) * 8, 2 * k + ((lane / 8) % 2)));
#pragma unroll
            for (int m = 0; m < M; m++)
                if (!coarse || !m) {
#pragma unroll
                    for (int n = 0; n < N; n++) {
                        mma(a[m], b[n].x, b[n].y, acc[m][2 * n]);
                        mma(a[m], b[n].z, b[n].w, acc[m][2 * n + 1]);
                    }
                }
        }
    }
// Interleaved filters assign each lane four adjacent output pairs.
#pragma unroll
    for (int n = 0; n < WN / 32; ++n) {
        half2 b[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
            b[i] = bias[n * 16 + 4 * i];
#pragma unroll
        for (int r = 0; r < 2 * M; r++) {
            U val[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                val[i] = activate(acc[r / 2][4 * n + i][r % 2], b[i]);
            const auto vec = make_uint4(val[0], val[1], val[2], val[3]);
            const int pixel = r0 + wm + r * 8 + lane / 4;
            const int row = neck ? expanded<O == 512 ? 20 : 40>(pixel) : pixel;
            if constexpr (Dual) {
                static_assert(I == O && (O == 64 || O == 128 || O == 256) && !Split);
                const int start = c0 + wn + 32 * n;
                uint4 *dest = (start < O / 2) ? y : second;
                dest[row * (O / 16) + start % (O / 2) / 8 + lane % 4] = vec;
            } else if (!(paddedNeck || pad40) || pixel < 1600)
                y[row * (O / 8) + (c0 + wn) / 8 + n * 4 + lane % 4] = vec;
        }
    }
}
template <int I, int O, int BM, int BN, int WM, int WN, int K, int S, int Split = 0, bool Dual = false>
int invoke(const void *x, const void *w, void *y, cudaStream_t st, const void *other = nullptr,
           void *second = nullptr) {
    constexpr int sites = (I == 768 || (I == 1024 && O == 512) || (I == 256 && (Dual || Split))) ? 1600
                          : (I >= 384 || I == 256 || (I == 128 && (Dual || Split)))              ? 6400
                                                                                                 : 25600;
    static_assert(sites % BM == 0 || (I == 768 && O == 512 && Split && !Dual) || (I == 1024 && O == 512));
    static_assert(I == 64 || I == 128 || I == 192 || I == 256 || I == 384 || I == 768 || I == 1024);
    static_assert(Split % K == 0 && Split < I);
    constexpr int bytes = (BM + BN) * K * 2 * S;
    constexpr int nt = 32 * (BM / WM) * (BN / WN);
    if constexpr (bytes > 49152) {
        static const auto ok = cudaFuncSetAttribute(gemm<I, O, BM, BN, WM, WN, K, S, Split, Dual>,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (ok != cudaSuccess)
            return ok;
    }
    gemm<I, O, BM, BN, WM, WN, K, S, Split, Dual><<<dim3((sites + BM - 1) / BM, O / BN), nt, bytes, st>>>(
        (const uint4 *)x, (const uint4 *)w, (uint4 *)y, (const uint4 *)other, (uint4 *)second);
    return cudaPeekAtLastError();
}
} // namespace projection
