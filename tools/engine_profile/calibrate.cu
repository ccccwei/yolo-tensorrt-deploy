// nvcc -std=c++17 -O3 -arch=sm_86 tools/engine_profile/calibrate.cu -lcublas -o calibrate
// ./calibrate > calibration.csv
//
// Empirical reference rates for large operations on the first visible device.
// Copy counts logical bytes read + written, not measured DRAM transactions.
// GEMM counts two FLOPs per dense FMA. cuBLAS chooses the actual tactic.
// Neither reference predicts a small convolution's latency or measures stalls.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
constexpr int threads = 256;
constexpr int vectors = (128 << 20) / sizeof(uint4);
constexpr int n = 4096;
constexpr std::uint64_t copyBytes = 2ULL * vectors * sizeof(uint4);
constexpr std::uint64_t gemmFlops = 2ULL * n * n * n;
constexpr int rounds = 9;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(status));
}

// Populate all arrays outside the timed region. Mix distinct indices to avoid
// constant/compressible data and keep half inputs finite and roughly centered.
__device__ unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

__global__ void fillVectors(uint4* data, unsigned seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned k = 4 * i + seed;
    data[i] = make_uint4(mix(k), mix(k + 1), mix(k + 2), mix(k + 3));
}

__global__ void fillMatrices(__half* a, __half* b) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    a[i] = __float2half(((mix(i) & 65535U) + 0.5f) / 65536.0f - 0.5f);
    b[i] = __float2half(((mix(i + n * n) & 65535U) + 0.5f) / 65536.0f - 0.5f);
}

__global__ void copyVectors(const uint4* __restrict__ src, uint4* __restrict__ dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}

void run() {
    static_assert(vectors % threads == 0 && (n * n) % threads == 0);
    cublasHandle_t handle;
    check(cublasCreate(&handle));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    uint4 *src, *dst;
    __half *a, *b, *c16;
    float* c32;
    check(cudaMalloc(&src, vectors * sizeof(uint4)));
    check(cudaMalloc(&dst, vectors * sizeof(uint4)));
    check(cudaMalloc(&a, n * n * sizeof(__half)));
    check(cudaMalloc(&b, n * n * sizeof(__half)));
    check(cudaMalloc(&c16, n * n * sizeof(__half)));
    check(cudaMalloc(&c32, n * n * sizeof(float)));
    fillVectors<<<vectors / threads, threads>>>(src, 1);
    fillVectors<<<vectors / threads, threads>>>(dst, 1 + 4 * vectors);
    fillMatrices<<<n * n / threads, threads>>>(a, b);
    check(cudaGetLastError());

    const __half one16 = __float2half(1.0f), zero16 = __float2half(0.0f);
    const float one32 = 1.0f, zero32 = 0.0f;
    auto launch = [&](int test) {
        if (test == 0) {
            copyVectors<<<vectors / threads, threads>>>(src, dst);
            return;
        }
        // C = A^T B, column major. The scalar and output types match accumulation.
        const bool fp16 = test == 1;
        const void* alpha = fp16 ? static_cast<const void*>(&one16) : &one32;
        const void* beta = fp16 ? static_cast<const void*>(&zero16) : &zero32;
        check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n,
                           alpha, a, CUDA_R_16F, n, b, CUDA_R_16F, n, beta,
                           fp16 ? static_cast<void*>(c16) : c32, fp16 ? CUDA_R_16F : CUDA_R_32F, n,
                           fp16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    // All launches and events use the same default stream. Warm up both
    // cuBLAS algorithms and the copy before recording any timed batch.
    for (int i = 0; i < 20; ++i)
        for (int test = 0; test < 3; ++test) launch(test);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(nullptr));

    constexpr const char* names[] = {"copy_uint4", "gemm_fp16_acc16", "gemm_fp16_acc32"};
    std::cout << "round,benchmark,iterations,elapsed_ms,ms_per_iter,work_per_iter,rate,unit\n"
              << std::fixed << std::setprecision(8);
    for (int round = 0; round < rounds; ++round) {
        // Rotate order to distribute warm-up and clock drift across tests.
        for (int slot = 0; slot < 3; ++slot) {
            const int test = (slot + round) % 3;
            const int iterations = test == 0 ? 32 : 16;
            check(cudaEventRecord(start));
            for (int i = 0; i < iterations; ++i) launch(test);
            check(cudaGetLastError());
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float elapsed = 0;
            check(cudaEventElapsedTime(&elapsed, start, stop));
            if (!(elapsed > 0)) throw std::runtime_error("Invalid event duration");
            const double ms = static_cast<double>(elapsed) / iterations;
            const auto work = test == 0 ? copyBytes : gemmFlops;
            const double rate = work / ms / (test == 0 ? 1e6 : 1e9);
            std::cout << round + 1 << ',' << names[test] << ',' << iterations << ',' << elapsed
                      << ',' << ms << ',' << work << ',' << rate
                      << (test == 0 ? ",GB/s\n" : ",TFLOP/s\n");
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cublasDestroy(handle));
    check(cudaFree(src));
    check(cudaFree(dst));
    check(cudaFree(a));
    check(cudaFree(b));
    check(cudaFree(c16));
    check(cudaFree(c32));
    if (!std::cout.flush()) throw std::runtime_error("Cannot write CSV");
}
} // namespace

int main() {
    try {
        run();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
