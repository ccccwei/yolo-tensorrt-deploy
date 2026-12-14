#include <math_constants.h>
// Each warp owns one 400-element attention row. The first 144 columns
// have a partner 256 columns away in the reference's 256-thread CTA.
// Preserve the original floating-point reduction topology including the
// sequential sum of eight 32-lane subgroups. Only numerators round to half.
__global__ void soft(const half* __restrict__ scores, half* __restrict__ weights) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    scores += row * 400;
    weights += row * 400;
    float values[13];
    float maximum = -CUDART_INF_F;
    #pragma unroll
    for (int i = 0; i < 13; ++i) {
        const int index = i * 32 + lane;
        values[i] = index < 400 ? __half2float(scores[index]) : -CUDART_INF_F;
        maximum = fmaxf(maximum, values[i]);
    }
    #pragma unroll
    for (int stride = 1; stride < 32; stride *= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, stride));
    #pragma unroll
    for (int i = 0; i < 13; ++i) values[i] = __expf(values[i] - maximum);
    float parts[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        parts[i] = i < 5 ? values[i] + values[i + 8] : values[i];
    #pragma unroll
    for (int stride = 1; stride < 32; stride *= 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            parts[i] += __shfl_xor_sync(0xffffffffu, parts[i], stride);
    }
    float sum = parts[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) sum += parts[i];
    float inverse;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inverse) : "f"(sum));
    #pragma unroll
    for (int i = 0; i < 13; ++i) {
        const int index = i * 32 + lane;
        if (index < 400) weights[index] = __float2half_rn(__half2float(__float2half_rn(values[i])) * inverse);
    }
}
