#pragma once
#include "gemm.cuh"

namespace front {
using namespace projection;

// K3 computes all 128 channels; K4 consumes only columns [64,128).
// Load each new K3 stage while consuming its predecessor. Its final stage
// occupies slot zero, leaving recycled memory for K4 features and filters.
template <int BM, int WM, int WN, int Stages, int DN, int KT> struct Shape {
    static constexpr int NT = 32 * BM / WM * (128 / WN);
    static constexpr int DM = 32 * BM * 64 / NT / DN;
    static constexpr int bytes = (BM + 128) * KT * 2;
    static constexpr int needed = bytes + 128 * (BM + 64);
    static constexpr int smem = bytes * Stages > needed ? bytes * Stages : needed;
};

template <int BM, int WM, int WN, int Stages, int DN, int KT>
__global__ void combine(const uint4 *__restrict__ x, const uint4 *__restrict__ w,
                        const uint4 *__restrict__ w2, uint4 *__restrict__ y, uint4 *__restrict__ a,
                        uint4 *__restrict__ b) {
    using P = Shape<BM, WM, WN, Stages, DN, KT>;
    constexpr int NT = P::NT, bytes = P::bytes, DM = P::DM, Steps = 128 / KT;
    static_assert(25600 % BM == 0 && Steps >= Stages && DM % 16 == 0 && BM % DM == 0);
    extern __shared__ uint4 ring[];
    const U sm = U(__cvta_generic_to_shared(ring)), s2 = sm + bytes, s3 = s2 + BM * 128;
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int wm = warp / (128 / WN) * WM, wn = warp % (128 / WN) * WN, r0 = blockIdx.x * BM;
    const int dm = warp / (64 / DN) * DM, dn = warp % (64 / DN) * DN;
    const auto *bias = reinterpret_cast<const half2 *>(w + 128 * 128 / 8) + wn / 2 + lane % 4;
    const auto *bias2 = reinterpret_cast<const half2 *>(w2 + 64 * 64 / 8) + dn / 2 + lane % 4;
    x += r0 * 16;
    U acc[WM / 16][WN / 8][2] = {};
    auto stage = [&](int step) { return sm + ((step + Steps * (Stages - 1) + 1) % Stages) * bytes; };
    auto tile = [&](int step) {
        input<BM, KT, NT, 128>(stage(step), x, step);
        input<128, KT, NT, 128>(stage(step) + BM * KT * 2, w, step);
    };
#pragma unroll
    for (int s = 0; s < Stages - 1; ++s) {
        tile(s);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
#pragma unroll
    for (int s = 0; s < Steps; ++s) {
        asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2) : "memory");
        __syncthreads();
        if (s + Stages - 1 < Steps)
            tile(s + Stages - 1);
        if (s == Steps - 1)
            input<64, 64, NT, 64>(s3, w2, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
        for (int k = 0; k < KT / 16; ++k) {
            Frag u[WM / 16], v[WN / 16];
#pragma unroll
            for (int m = 0; m < WM / 16; ++m)
                u[m] = load(stage(s) + offset<KT>(wm + m * 16 + lane % 16, k * 2 + lane / 16));
#pragma unroll
            for (int n = 0; n < WN / 16; ++n)
                v[n] = load(stage(s) + BM * KT * 2 +
                            offset<KT>(wn + n * 16 + lane % 8 + lane / 16 * 8, k * 2 + lane / 8 % 2));
#pragma unroll
            for (int m = 0; m < WM / 16; ++m) {
#pragma unroll
                for (int n = 0; n < WN / 16; ++n) {
                    mma(u[m], v[n].x, v[n].y, acc[m][2 * n]);
                    mma(u[m], v[n].z, v[n].w, acc[m][2 * n + 1]);
                }
            }
        }
    }
#pragma unroll
    for (int n = 0; n < WN / 32; ++n) {
        half2 bs[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            bs[i] = bias[n * 16 + i * 4];
#pragma unroll
        for (int r = 0; r < WM / 8; ++r) {
            U vals[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                vals[i] = activate(acc[r / 2][4 * n + i][r % 2], bs[i]);
            const auto vec = make_uint4(vals[0], vals[1], vals[2], vals[3]);
            const int row = wm + r * 8 + lane / 4, col = wn / 8 + n * 4 + lane % 4;
            y[(r0 + row) * 16 + col] = vec;
            if (col >= 8)
                ring[(bytes + offset<64>(row, col - 8)) / 16] = vec;
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    U result[DM / 16][DN / 8][2] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        Frag u[DM / 16], v[DN / 16];
#pragma unroll
        for (int m = 0; m < DM / 16; ++m)
            u[m] = load(s2 + offset<64>(dm + m * 16 + lane % 16, k * 2 + lane / 16));
#pragma unroll
        for (int n = 0; n < DN / 16; ++n)
            v[n] = load(s3 + offset<64>(dn + n * 16 + lane % 8 + lane / 16 * 8, k * 2 + lane / 8 % 2));
#pragma unroll
        for (int m = 0; m < DM / 16; ++m) {
#pragma unroll
            for (int n = 0; n < DN / 16; ++n) {
                mma(u[m], v[n].x, v[n].y, result[m][2 * n]);
                mma(u[m], v[n].z, v[n].w, result[m][2 * n + 1]);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < DN / 32; ++n) {
        half2 bs[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            bs[i] = bias2[n * 16 + i * 4];
#pragma unroll
        for (int r = 0; r < DM / 8; ++r) {
            U vals[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                vals[i] = activate(result[r / 2][4 * n + i][r % 2], bs[i]);
            uint4 *dest = (dn + 32 * n == 0) ? a : b;
            dest[(r0 + dm + r * 8 + lane / 4) * 4 + lane % 4] =
                make_uint4(vals[0], vals[1], vals[2], vals[3]);
        }
    }
}

template <int BM, int WM, int WN, int S, int DN, int K>
int launch(const uint4 *x, const uint4 *w, const uint4 *w2, uint4 *y, uint4 *a, uint4 *b,
           cudaStream_t stream) {
    using P = Shape<BM, WM, WN, S, DN, K>;
    if constexpr (P::smem > 49152) {
        static const auto status = cudaFuncSetAttribute(combine<BM, WM, WN, S, DN, K>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize, P::smem);
        if (status != cudaSuccess)
            return status;
    }
    combine<BM, WM, WN, S, DN, K><<<25600 / BM, P::NT, P::smem, stream>>>(x, w, w2, y, a, b);
    return cudaPeekAtLastError();
}
} // namespace front
