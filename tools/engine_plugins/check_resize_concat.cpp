// Exercise the registered TensorRT plugin with all FP16 bit patterns, including NaN payloads.
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nvinfer1;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
    void* data{};
    explicit Buffer(size_t bytes) { check(cudaMalloc(&data, bytes)); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

static PluginTensorDesc desc(int channels, int side) {
    PluginTensorDesc result{};
    result.dims = Dims4{1, channels, side, side};
    result.format = TensorFormat::kHWC8;
    result.type = DataType::kHALF;
    return result;
}

static void checkCase(IPluginV2DynamicExt& plugin, int side) {
    constexpr size_t channels = 512;
    const size_t coarseElements = channels * side * side;
    const size_t skipElements = 4 * coarseElements;
    std::vector<uint16_t> coarse(coarseElements), skip(skipElements), actual(2 * skipElements);
    // Odd multipliers visit every 16-bit pattern in each 65536-element period.
    // Mix upper index bits as well so distant rows do not repeat periodically.
    for (size_t i = 0; i < coarse.size(); ++i) coarse[i] = (i * 10139u + (i >> 16u) * 233u) & 65535u;
    for (size_t i = 0; i < skip.size(); ++i) skip[i] = (i * 337u + (i >> 16u) * 397u + 1u) & 65535u;
    Buffer small(coarse.size() * 2), residual(skip.size() * 2), fused(actual.size() * 2);
    check(cudaMemcpy(small.data, coarse.data(), coarse.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(residual.data, skip.data(), skip.size() * 2, cudaMemcpyHostToDevice));
    const PluginTensorDesc inputs[] = {desc(channels, side), desc(channels, side * 2)};
    const PluginTensorDesc output = desc(2 * channels, side * 2);
    const void* in[] = {small.data, residual.data};
    void* out[] = {fused.data};
    if (plugin.enqueue(inputs, &output, in, out, nullptr, nullptr) != 0)
        throw std::runtime_error("Plugin enqueue failed");
    check(cudaMemcpy(actual.data(), fused.data, actual.size() * 2, cudaMemcpyDeviceToHost));
    for (int y = 0; y < 2 * side; ++y) {
        for (int x = 0; x < 2 * side; ++x) {
            const size_t pixel = y * 2 * side + x;
            const auto* left = coarse.data() + ((y / 2) * side + x / 2) * channels;
            const auto* right = skip.data() + pixel * channels;
            const auto* got = actual.data() + pixel * 2 * channels;
            if (!std::equal(left, left + channels, got) || !std::equal(right, right + channels, got + channels))
                throw std::runtime_error("Bit mismatch at output pixel " + std::to_string(pixel));
        }
    }
    std::printf("PASS side=%d, checked %zu FP16 words against CPU resize + concat\n", side, actual.size());
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Usage: check_resize_concat /path/to/libresize_concat.so");
        if (!dlopen(argv[1], RTLD_NOW | RTLD_LOCAL)) throw std::runtime_error(dlerror());
        auto* creator = getPluginRegistry()->getPluginCreator("YoloResizeConcatHWC8", "1", "");
        if (!creator) throw std::runtime_error("Plugin registration failed");
        std::unique_ptr<IPluginV2> owner(creator->createPlugin("test", nullptr));
        auto* plugin = dynamic_cast<IPluginV2DynamicExt*>(owner.get());
        if (!plugin || plugin->initialize() != 0) throw std::runtime_error("Plugin initialization failed");
        checkCase(*plugin, 20);
        checkCase(*plugin, 40);
        plugin->terminate();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
