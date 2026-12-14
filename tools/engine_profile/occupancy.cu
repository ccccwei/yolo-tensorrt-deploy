// nvcc -std=c++17 -O2 tools/engine_profile/occupancy.cu -o occupancy
// ./occupancy fast.tsv [device_ordinal] > occupancy.csv
//
// Read request 1 of kernel_trace.cpp's start-time-ordered trace. Select the
// device that produced it. No kernel is launched. The trace lacks per-function
// attributes, so assume the default L1/shared carveout, one block barrier,
// no additional launch bounds, and opt-in to the observed dynamic shared size.
// Occupancy is a resource ceiling for a single kernel. Waves count grid blocks
// divided by whole-device resident capacity, including a fractional last wave.
// Neither quantity measures scheduling, warp stalls or actual SM utilization.
#include <cuda_runtime_api.h>
#include <cuda_occupancy.h>

#include <array>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
constexpr char header[] =
    "request\tstart_ns\tend_ns\tcontext\tstream\tcorrelation\tgrid_x\tgrid_y\tgrid_z\tblock_x\tblock_y\tblock_z"
    "\tregisters_per_thread\tstatic_shared_bytes\tdynamic_shared_bytes\tkernel";

int nonnegative(const std::string& text) {
    int value = 0;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0)
        throw std::runtime_error("Invalid integer: " + text);
    return value;
}

std::string limits(unsigned mask) {
    std::string names;
    auto add = [&](unsigned flag, const char* name) {
        if (mask & flag) {
            if (!names.empty()) names += '|';
            names += name;
        }
    };
    add(OCC_LIMIT_WARPS, "warps");
    add(OCC_LIMIT_REGISTERS, "registers");
    add(OCC_LIMIT_SHARED_MEMORY, "shared_memory");
    add(OCC_LIMIT_BLOCKS, "blocks");
    add(OCC_LIMIT_BARRIERS, "barriers");
    return names;
}

void analyze(std::istream& trace, const cudaDeviceProp& device, std::ostream& csv) {
    std::string line;
    if (!std::getline(trace, line) || line != header)
        throw std::runtime_error("Expected a kernel_trace.cpp TSV");
    const cudaOccDeviceProp properties(device);
    const cudaOccDeviceState state;
    const int maxWarps = device.maxThreadsPerMultiProcessor / device.warpSize;
    csv << "kernel_index,grid_blocks,threads_per_block,registers_per_thread,static_shared_bytes,"
           "dynamic_shared_bytes,allocated_registers_per_block,allocated_shared_bytes_per_block,"
           "warps_per_block,active_blocks_per_sm,max_warps_per_sm,theoretical_occupancy_pct,"
           "sm_count,blocks_per_wave,waves,limiting_factors,kernel\n";
    csv << std::fixed << std::setprecision(6);
    int index = 0;
    while (std::getline(trace, line)) {
        std::istringstream row(line);
        std::array<std::string, 16> fields;
        for (auto& field : fields) {
            if (!std::getline(row, field, '\t') || field.empty())
                throw std::runtime_error("Incomplete TSV row " + std::to_string(index + 2));
        }
        if (!row.eof()) throw std::runtime_error("Extra TSV columns");
        if (fields[0] != "1") break;
        ++index;
        std::uint64_t blocks = 1;
        int threads = 1;
        for (int axis = 0; axis < 3; ++axis) {
            const int grid = nonnegative(fields[6 + axis]);
            const int block = nonnegative(fields[9 + axis]);
            if (grid == 0 || grid > device.maxGridSize[axis] || block == 0 ||
                block > device.maxThreadsDim[axis] || block > device.maxThreadsPerBlock / threads)
                throw std::runtime_error("Invalid launch dimensions at kernel " + std::to_string(index));
            blocks *= grid;
            threads *= block;
        }

        cudaOccFuncAttributes attributes;
        attributes.maxThreadsPerBlock = device.maxThreadsPerBlock;
        attributes.numRegs = nonnegative(fields[12]);
        attributes.sharedSizeBytes = nonnegative(fields[13]);
        attributes.shmemLimitConfig = FUNC_SHMEM_LIMIT_OPTIN;
        attributes.maxDynamicSharedSizeBytes = nonnegative(fields[14]);
        attributes.numBlockBarriers = 1;
        if (attributes.numRegs > device.regsPerBlock ||
            attributes.sharedSizeBytes + attributes.maxDynamicSharedSizeBytes > device.sharedMemPerMultiprocessor)
            throw std::runtime_error("Incompatible launch resources at kernel " + std::to_string(index));
        cudaOccResult result{};
        const auto status = cudaOccMaxActiveBlocksPerMultiprocessor(
            &result, &properties, &attributes, &state, threads, attributes.maxDynamicSharedSizeBytes);
        const int active = result.activeBlocksPerMultiprocessor;
        if (status != CUDA_OCC_SUCCESS || active <= 0)
            throw std::runtime_error("No valid occupancy at kernel " + std::to_string(index) +
                                     " (cudaOcc status " + std::to_string(status) + ")");
        const int warps = (threads + device.warpSize - 1) / device.warpSize;
        const int capacity = device.multiProcessorCount * active;
        csv << index << ',' << blocks << ',' << threads << ',' << attributes.numRegs << ','
            << attributes.sharedSizeBytes << ',' << attributes.maxDynamicSharedSizeBytes << ','
            << result.allocatedRegistersPerBlock << ',' << result.allocatedSharedMemPerBlock << ','
            << warps << ',' << active << ',' << maxWarps << ',' << 100.0 * active * warps / maxWarps << ','
            << device.multiProcessorCount << ',' << capacity << ',' << static_cast<double>(blocks) / capacity
            << ',' << limits(result.limitingFactors) << ',' << std::quoted(fields.back(), '"', '"') << '\n';
    }
    if (trace.bad() || index == 0) throw std::runtime_error("Could not read request 1");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 3) throw std::runtime_error("Usage: occupancy TRACE.tsv [DEVICE=0] > output.csv");
        std::ifstream trace(argv[1]);
        if (!trace) throw std::runtime_error("Cannot open trace");
        cudaDeviceProp device{};
        const auto status = cudaGetDeviceProperties(&device, argc == 3 ? nonnegative(argv[2]) : 0);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        std::cerr << device.name << " SM " << device.major << '.' << device.minor
                  << ", " << device.multiProcessorCount << " SMs, theoretical occupancy only\n";
        std::ostringstream csv;
        analyze(trace, device, csv);
        std::cout << csv.str() << std::flush;
        if (!std::cout) throw std::runtime_error("Cannot write CSV");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
