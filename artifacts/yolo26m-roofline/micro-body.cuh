#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <new>
#include <string>

// Experimental, fixed to the four 160x160x32 convolutions in YOLO26m.
namespace yolo_narrow {
using namespace nvinfer1;
constexpr char kPlugin[] = "YoloNarrow";
constexpr char kVersion[] = "1";

__device__ __forceinline__ half2 pairValue(unsigned bits) {
    half2 v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}
__device__ __forceinline__ unsigned bitsOf(half2 v) {
    unsigned bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ half silu(half v, half skip) {
    const float x = __half2float(v);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return __float2half_rn(fmaf(x, fmaf(0.5f, t, 0.5f), __half2float(skip)));
}

// Each row of 8 pixels maps to 8 different 16-byte banks for ldmatrix.
__device__ __forceinline__ int swizzle(int pixel, int slice) {
    return pixel * 4 + (slice ^ ((pixel >> 1) & 3));
}

template<bool Residual>
__global__ void narrow(const uint4* __restrict__ x, const uint4* __restrict__ weights,
                       const uint4* skip, uint4* y) {
    // Four warps cover 16x8 output pixels, including a 1-pixel input halo.
    __shared__ uint4 tile[18 * 10 * 4];
    const int tx = threadIdx.x, warp = tx / 32, lane = tx % 32;
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 8;
    const int wx = (warp % 2) * 8, wy = (warp / 2) * 4;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        int i = tx + j * 128;
        if (i < 720) {
            int pixel = i / 4, c = i % 4;
            int ix = x0 + pixel % 18 - 1, iy = y0 + pixel / 18 - 1;
            bool inside = unsigned(ix) < 160 && unsigned(iy) < 160;
            auto address = unsigned(__cvta_generic_to_shared(&tile[swizzle(pixel, c)]));
            int source = inside ? ((iy * 160 + ix) * 4 + c) : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(address), "l"(x + source), "r"(inside ? 16 : 0) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const int col = lane % 4;
    const int base = ((y0 + wy) * 160 + x0 + wx + lane / 4) * 4 + col;
    half2 add[4][4];
    if constexpr (Residual) {
        #pragma unroll
        for (int row = 0; row < 4; ++row)
            for (int n = 0; n < 4; ++n) add[row][n] = reinterpret_cast<const half2*>(skip)[(base-col + row * 640 + n)*4+col];
    }
    unsigned acc[2][4][2] = {};
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        uint4 b[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) b[n] = weights[(tap * 4 + n) * 32 + lane];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int p = (wy + m * 2 + tap / 3 + (lane / 8) % 2) * 18 + wx + lane % 8 + tap % 3;
                const auto address = unsigned(__cvta_generic_to_shared(&tile[swizzle(p, k*2 + lane/16)]));
                unsigned a[4];
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address) : "memory");
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                        : "+r"(acc[m][n][0]), "+r"(acc[m][n][1])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                          "r"(k ? b[n].z : b[n].x), "r"(k ? b[n].w : b[n].y));
                }
            }
        }
    }
    // Reuse the input allocation after all warps finish loading it.
    __syncthreads();
    uint4* stage = tile + warp * 32 * 5;
    const auto* bias = reinterpret_cast<const half2*>(weights + 1152);
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const half2 shift = bias[4 * n + col];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const half2 v = pairValue(acc[r/2][n][r%2]);
            reinterpret_cast<half2*>(stage)[(r*8 + lane/4)*20 + 4*n + col] =
                v;
        }
    }
    __syncwarp();
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint4 v = stage[(r*8 + lane/4)*5 + col];
        y[base + r*640] = v;
    }
}

}
