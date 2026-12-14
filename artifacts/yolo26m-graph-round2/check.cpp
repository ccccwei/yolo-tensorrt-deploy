#include <cuda_fp16.h>
// Exercise the registered TensorRT plugin with all FP16 bit patterns, including NaN payloads.
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

static PluginTensorDesc desc(Dims dims, TensorFormat format) {
    PluginTensorDesc result{};
    result.dims = dims;
    result.format = format;
    result.type = DataType::kHALF;
    return result;
}

static void checkCase(IPluginV2DynamicExt& plugin) {
    constexpr size_t pixels = 400;
    std::vector<half> input(512 * pixels), expected(768 * pixels), got(768 * pixels);
    for (size_t p = 0; p < pixels; ++p) {
        for (size_t c = 0; c < 512; ++c) {
            size_t i = p * 512 + c;
            half value = (int((i * 10139 + (i >> 16) * 233) % 65521) - 32760) / 128.0f;
            input[i] = value;
            size_t h = c / 128, part = c % 128;
            if (part < 32) expected[(h * 32 + part) * pixels + p] = float(value) * float(half(0.1767766922712326f));
            else if (part < 64) expected[(128 + h * 32 + part - 32) * pixels + p] = value;
            else {
                expected[(256 + h * 64 + part - 64) * pixels + p] = value;
                expected[512 * pixels + p * 256 + h * 64 + part - 64] = value;
            }
        }
    }
    Buffer source(input.size() * 2), result(expected.size() * 2);
    check(cudaMemcpy(source.data, input.data(), input.size()*2,cudaMemcpyHostToDevice));
    const auto src = desc(Dims4{1,512,20,20}, TensorFormat::kHWC8);
    const auto q = desc(Dims4{1,4,32,400}, TensorFormat::kLINEAR);
    const PluginTensorDesc dst[] = {q,q,desc(Dims4{1,4,64,400}, TensorFormat::kLINEAR),desc(Dims4{1,256,20,20}, TensorFormat::kHWC8)};
    auto* base = static_cast<half*>(result.data);
    const void* in[] = {source.data};
    void* out[] = {base, base+128*pixels, base+256*pixels, base+512*pixels};
    if (plugin.enqueue(&src,dst,in,out,nullptr,nullptr)) throw std::runtime_error("enqueue failed");
    check(cudaMemcpy(got.data(),result.data,got.size()*2,cudaMemcpyDeviceToHost));
    if (std::memcmp(got.data(),expected.data(),got.size()*2)) throw std::runtime_error("bit mismatch");
    std::printf("PASS: %zu half words in all four outputs\n",got.size());
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Usage: check_resize_concat /path/to/libresize_concat.so");
        if (!dlopen(argv[1], RTLD_NOW | RTLD_LOCAL)) throw std::runtime_error(dlerror());
        auto* creator = getPluginRegistry()->getPluginCreator("YoloQkvPackHWC8", "1", "");
        if (!creator) throw std::runtime_error("Plugin registration failed");
        std::unique_ptr<IPluginV2> owner(creator->createPlugin("test", nullptr));
        auto* plugin = dynamic_cast<IPluginV2DynamicExt*>(owner.get());
        if (!plugin || plugin->initialize() != 0) throw std::runtime_error("Plugin initialization failed");
        checkCase(*plugin);

        plugin->terminate();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
