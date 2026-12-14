// CUDA 11.8 CUPTI activity probe for static YOLO26m TensorRT 8.6 FP32 I/O.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <cuda_profiler_api.h>
#include <cupti_activity.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace nvinfer1;

void check(CUptiResult r) {
    if (r == CUPTI_SUCCESS) return;
    const char* message = nullptr;
    cuptiGetResultString(r, &message);
    throw std::runtime_error(std::string("CUPTI: ") + (message ? message : "unknown error"));
}

void check(cudaError_t r) {
    if (r != cudaSuccess) throw std::runtime_error(cudaGetErrorString(r));
}

class Logger final : public ILogger {
    void log(Severity level, const char* message) noexcept override {
        if (level <= Severity::kWARNING) std::cerr << message << '\n';
    }
};

std::vector<char> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0) throw std::runtime_error(std::string("Cannot open ") + path);
    const std::streamsize n = f.tellg();
    std::vector<char> bytes(n);
    if (!f.seekg(0).read(bytes.data(), n)) throw std::runtime_error("Incomplete file");
    return bytes;
}

struct Kernel {
    uint64_t start, end;
    uint32_t context, stream, correlation;
    int32_t grid[3], block[3];
    uint16_t regs;
    int32_t shared_static, shared_dynamic;
    std::string name;
};

struct Copy {
    uint64_t start, end, bytes;
    uint32_t context, stream, correlation;
    unsigned kind;
};

std::vector<Copy> copies;
std::mutex trace_mutex;
std::vector<Kernel> kernels;
size_t dropped = 0;
CUptiResult callback_status = CUPTI_SUCCESS;

void CUPTIAPI get_buffer(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = 1U << 20;
    *buffer = static_cast<uint8_t*>(std::malloc(*size)); // aligned for CUpti_Activity records
    if (!*buffer) *size = 0;
    *max_records = 0;
}

void CUPTIAPI release_buffer(CUcontext ctx, uint32_t stream, uint8_t* buffer, size_t, size_t valid_size) {
    std::lock_guard<std::mutex> lock(trace_mutex);
    CUpti_Activity* record = nullptr;
    while (valid_size) {
        const auto status = cuptiActivityGetNextRecord(buffer, valid_size, &record);
        if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (status != CUPTI_SUCCESS) { callback_status = status; break; }
        if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const auto* copy = reinterpret_cast<CUpti_ActivityMemcpy5*>(record);
            copies.push_back({copy->start, copy->end, copy->bytes, copy->contextId,
                              copy->streamId, copy->correlationId, copy->copyKind});
            continue;
        }
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto* k = reinterpret_cast<CUpti_ActivityKernel8*>(record);
        kernels.push_back({k->start, k->end, k->contextId, k->streamId, k->correlationId,
                           {k->gridX, k->gridY, k->gridZ}, {k->blockX, k->blockY, k->blockZ},
                           k->registersPerThread, k->staticSharedMemory, k->dynamicSharedMemory,
                           k->name ? k->name : ""});
    }
    if (valid_size) {
        size_t lost = 0;
        const auto status = cuptiActivityGetNumDroppedRecords(ctx, stream, &lost);
        if (status != CUPTI_SUCCESS) callback_status = status;
        dropped += lost;
    }
    std::free(buffer);
}

struct Buffers {
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    void* input{};
    void* output{};
    ~Buffers() {
        if (stream) cudaStreamSynchronize(stream);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        if (output) cudaFree(output);
        if (input) cudaFree(input);
        if (stream) cudaStreamDestroy(stream);
    }
};

void check_io(const ICudaEngine& engine, const char* name, TensorIOMode mode, std::vector<int32_t> shape) {
    const Dims dims = engine.getTensorShape(name);
    if (engine.getTensorIOMode(name) != mode || engine.getTensorDataType(name) != DataType::kFLOAT ||
        engine.getTensorFormat(name) != TensorFormat::kLINEAR || engine.getTensorLocation(name) != TensorLocation::kDEVICE ||
        dims.nbDims != static_cast<int>(shape.size()) || !std::equal(shape.begin(), shape.end(), dims.d))
        throw std::runtime_error(std::string("Unexpected tensor: ") + name);
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 5) throw std::runtime_error("Usage: kernel_trace ENGINE INPUT_FP32.bin NEW_TRACE.tsv|- graph|enqueue|ncu [PLUGIN.so ...]");
        const std::string mode = argv[4];
        const bool ncu = mode == "ncu";
        if (!ncu && mode != "graph" && mode != "enqueue") throw std::runtime_error("Choose graph, enqueue or ncu");
        if (ncu != (std::string(argv[3]) == "-")) throw std::runtime_error("Use - as output only for ncu");
        if (!ncu && std::ifstream(argv[3]).good()) throw std::runtime_error("Trace file already exists");
        int requests = 4;
        if (const char* count = std::getenv("YOLO_TRACE_REQUESTS")) {
            char* end = nullptr;
            const long value = std::strtol(count, &end, 10);
            if (*end || value < 1 || value > 256) throw std::runtime_error("YOLO_TRACE_REQUESTS must be 1..256");
            requests = static_cast<int>(value);
        }
        for (int i = 5; i < argc; ++i) {
            if (!dlopen(argv[i], RTLD_NOW | RTLD_GLOBAL)) throw std::runtime_error(dlerror());
        }
        if (!ncu) {
            check(cuptiActivityRegisterCallbacks(get_buffer, release_buffer));
            check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
            check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
        }
        Logger logger;
        const auto plan = read_file(argv[1]), input = read_file(argv[2]);
        if (input.size() != 1U * 3 * 640 * 640 * sizeof(float)) throw std::runtime_error("Unexpected input file size");
        std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("Cannot create TensorRT runtime");
        std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(plan.data(), plan.size()));
        if (!engine || engine->getNbIOTensors() != 2) throw std::runtime_error("Incompatible engine");
        check_io(*engine, "images", TensorIOMode::kINPUT, {1, 3, 640, 640});
        check_io(*engine, "output0", TensorIOMode::kOUTPUT, {1, 300, 6});
        std::unique_ptr<IExecutionContext> context(engine->createExecutionContext());
        if (!context) throw std::runtime_error("Cannot create context");
        Buffers cuda;
        check(cudaStreamCreateWithFlags(&cuda.stream, cudaStreamNonBlocking));
        check(cudaMalloc(&cuda.input, input.size()));
        check(cudaMalloc(&cuda.output, 1U * 300 * 6 * sizeof(float)));
        if (!context->setTensorAddress("images", cuda.input) || !context->setTensorAddress("output0", cuda.output))
            throw std::runtime_error("Cannot bind buffer");
        check(cudaMemcpy(cuda.input, input.data(), input.size(), cudaMemcpyHostToDevice));
        auto enqueue = [&]() {
            if (!context->enqueueV3(cuda.stream)) throw std::runtime_error("enqueueV3 failed");
        };
        enqueue();
        check(cudaStreamSynchronize(cuda.stream));
        if (mode == "graph") {
            check(cudaStreamBeginCapture(cuda.stream, cudaStreamCaptureModeGlobal));
            enqueue();
            check(cudaStreamEndCapture(cuda.stream, &cuda.graph));
            check(cudaGraphInstantiate(&cuda.executable, cuda.graph, nullptr, nullptr, 0));
        }
        auto run = [&]() {
            if (cuda.executable) check(cudaGraphLaunch(cuda.executable, cuda.stream));
            else enqueue();
            check(cudaStreamSynchronize(cuda.stream));
        };
        for (int i = 0; i < 24; ++i) run();
        if (ncu) {
            // Nsight Compute owns CUPTI in this mode. Profile one warm enqueue
            // so each call is identifiable even on releases without graph replay.
            check(cudaProfilerStart());
            run();
            check(cudaProfilerStop());
            return 0;
        }
        check(cuptiActivityFlushAll(0));
        {
            std::lock_guard<std::mutex> lock(trace_mutex);
            kernels.clear();
            copies.clear();
        }
        std::vector<std::array<uint64_t, 2>> windows(requests);
        for (auto& bounds : windows) {
            check(cuptiGetTimestamp(&bounds[0]));
            run();
            check(cuptiGetTimestamp(&bounds[1]));
        }
        check(cuptiActivityFlushAll(0));
        check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
        std::lock_guard<std::mutex> lock(trace_mutex);
        check(callback_status);
        if (dropped) throw std::runtime_error("Dropped activity records: " + std::to_string(dropped));
        std::sort(kernels.begin(), kernels.end(), [](const Kernel& a, const Kernel& b) {return a.start < b.start;});
        std::ofstream f(argv[3]);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f << "request\tstart_ns\tend_ns\tcontext\tstream\tcorrelation\tgrid_x\tgrid_y\tgrid_z\tblock_x\tblock_y\tblock_z"
             "\tregisters_per_thread\tstatic_shared_bytes\tdynamic_shared_bytes\tkernel\n";
        for (size_t i = 0; i < windows.size(); ++i) {
            unsigned count = 0;
            for (const auto& k : kernels) {
                if (k.start < windows[i][0] || k.end > windows[i][1]) continue;
                if (k.end <= k.start || k.name.empty() || k.name.find_first_of("\t\n\r") != std::string::npos)
                    throw std::runtime_error("Invalid activity record");
                f << i + 1 << '\t' << k.start << '\t' << k.end << '\t' << k.context << '\t' << k.stream << '\t' << k.correlation;
                for (auto v : k.grid) f << '\t' << v;
                for (auto v : k.block) f << '\t' << v;
                f << '\t' << k.regs << '\t' << k.shared_static << '\t' << k.shared_dynamic << '\t' << k.name << '\n';
                ++count;
            }
            std::cout << "Request " << i + 1 << ": " << count << " activity records, host interval "
                      << windows[i][1] - windows[i][0] << " ns\n";
            if (!count) throw std::runtime_error("No kernel timestamps inside request window");
        }
        f.close();
        std::ofstream copy_file(std::string(argv[3]) + ".copies.tsv");
        copy_file.exceptions(std::ios::badbit | std::ios::failbit);
        copy_file << "request\tstart_ns\tend_ns\tbytes\tcopy_kind\tcontext\tstream\tcorrelation\n";
        for (size_t i = 0; i < windows.size(); ++i)
            for (const auto& c : copies)
                if (c.start >= windows[i][0] && c.end <= windows[i][1])
                    copy_file << i + 1 << '\t' << c.start << '\t' << c.end << '\t' << c.bytes << '\t'
                              << c.kind << '\t' << c.context << '\t' << c.stream << '\t' << c.correlation << '\n';
        copy_file.close();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
