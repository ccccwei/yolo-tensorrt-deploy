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
// The two original TensorRT tactics round at different boundaries.
// Conv+SiLU rounds the biased value to half. Conv+SiLU+Add keeps the
// bias sum in float and performs the residual addition in the final FMA.
template<bool Residual>
__device__ __forceinline__ half activate(half v, half bias, half extra) {
    const float x = Residual ? __half2float(v) + __half2float(bias) : __half2float(__hadd(v, bias));
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    const float gate = fmaf(0.5f, t, 0.5f);
    return __float2half_rn(Residual ? fmaf(x, gate, __half2float(extra)) : x * gate);
}

// The row starts with one halo pixel. XOR groups of eight 16-byte
// slices by pairs of pixels so every 8-pixel window hits all eight slices.
__device__ __forceinline__ int slotOf(int x, int c) {
    return x * 4 + (c ^ ((x >> 1) & 3));
}

__device__ __forceinline__ void copy16(uint4* dst, const uint4* src, bool valid) {
    const unsigned address = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(address), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template<bool Residual>
__global__ void narrow(const uint4* __restrict__ x, const uint4* __restrict__ weights,
                       const uint4* skip, uint4* y) {
    // Assign 16 contiguous columns and two rows to a block on every
    // iteration. Only the final 80 halo vectors use a different layout.
    __shared__ uint4 tile[18 * 10 * 4];
    const int tx = threadIdx.x, warp = tx / 32, lane = tx % 32;
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 8;
    const int wx = (warp % 2) * 8, wy = (warp / 2) * 4;
    const int col = lane % 4;
    const int base = ((y0 + wy) * 160 + x0 + wx + lane / 4) * 4 + col;
    const int inside = (tx % 64) / 4;
    const int offset = slotOf(inside + 1, col);
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int sy = tx / 64 + 2 * j;
        const int iy = y0 + sy - 1;
        const bool valid = unsigned(iy) < 160;
        const int src = valid ? (iy * 160 + x0 + inside) * 4 + col : 0;
        copy16(tile + sy * 72 + offset, x + src, valid);
    }
    if (tx < 80) {
        const int sx = ((tx / 4) % 2) * 17;
        const int sy = tx / 8;
        const int ix = x0 + sx - 1, iy = y0 + sy - 1;
        const bool valid = unsigned(ix) < 160 && unsigned(iy) < 160;
        const int src = valid ? (iy * 160 + ix) * 4 + col : 0;
        copy16(tile + sy * 72 + slotOf(sx, col), x + src, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    uint4* stage = tile + warp * 128;
    uint4 add[4];
    if constexpr (Residual) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            auto& v = add[r];
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                : "l"(skip + base + r * 640) : "memory");
        }
    }
    unsigned shifts[4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const auto* bias = reinterpret_cast<const unsigned*>(weights + 1152);
        asm volatile("ld.global.ca.u32 %0, [%1];"
            : "=r"(shifts[n]) : "l"(bias + 4 * n + col) : "memory");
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
                const int p = (wy + m * 2 + tap / 3 + (lane / 8) % 2) * 72
                            + slotOf(wx + lane % 8 + tap % 3, k*2 + lane/16);
                const auto address = unsigned(__cvta_generic_to_shared(tile + p));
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
    __syncthreads();
    if constexpr (Residual) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) stage[r*32 + slotOf(lane/4, col)] = add[r];
        __syncwarp();
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const half2 shift = pairValue(shifts[n]);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const half2 v = pairValue(acc[r/2][n][r%2]);
            auto& slot = reinterpret_cast<half2*>(stage + r*32 + slotOf(lane/4, n))[col];
            const half2 extra = Residual ? slot : __float2half2_rn(0.0f);
            slot = __halves2half2(activate<Residual>(v.x, shift.x, extra.x),
                                  activate<Residual>(v.y, shift.y, extra.y));
        }
    }
    __syncwarp();
    #pragma unroll
    for (int r = 0; r < 4; ++r) y[base + r*640] = stage[r*32 + slotOf(lane/4, col)];
}

class Narrow final : public IPluginV2DynamicExt {
public:
    const char* getPluginType() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType* types, int32_t) const noexcept override { return types[0]; }


    DimsExprs getOutputDimensions(int32_t index, const DimsExprs* inputs, int32_t count, IExprBuilder&) noexcept override {
        if (index != 0 || (count != 2 && count != 3) || inputs[0].nbDims != 4 || inputs[1].nbDims != 1) return {};
        return inputs[0];
    }
    static bool feature(const PluginTensorDesc& t) noexcept {
        const auto& d = t.dims;
        return t.type == DataType::kHALF && t.format == TensorFormat::kHWC8 && d.nbDims == 4
            && d.d[0] == 1 && d.d[1] == 32 && d.d[2] == 160 && d.d[3] == 160;
    }
    static bool packed(const PluginTensorDesc& t) noexcept {
        return t.type == DataType::kHALF && t.format == TensorFormat::kLINEAR
            && t.dims.nbDims == 1 && t.dims.d[0] == 9248;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t ins, int32_t outs) noexcept override {
        if ((ins != 2 && ins != 3) || outs != 1 || pos < 0 || pos > ins) return false;
        return pos == 1 ? packed(desc[pos]) : feature(desc[pos]);
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t ins, const DynamicPluginTensorDesc*, int32_t) noexcept override {
        inputs_ = ins;
    }
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* input,
                    void* const* output, void*, cudaStream_t stream) noexcept override {
        if (!feature(in[0]) || !packed(in[1]) || !feature(out[0])) return 1;
        auto x = static_cast<const uint4*>(input[0]);
        auto w = static_cast<const uint4*>(input[1]);
        auto y = static_cast<uint4*>(output[0]);
        if (inputs_ == 2) narrow<false><<<dim3(10, 20), 128, 0, stream>>>(x, w, nullptr, y);
        else if (inputs_ == 3 && feature(in[2]))
            narrow<true><<<dim3(10, 20), 128, 0, stream>>>(x, w, static_cast<const uint4*>(input[2]), y);
        else return 1;
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    explicit Narrow(int32_t inputs = 0) : inputs_(inputs) {}
    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return sizeof(inputs_); }
    void serialize(void* buffer) const noexcept override { memcpy(buffer, &inputs_, sizeof(inputs_)); }
    Narrow* clone() const noexcept override {
        auto* copy = new (std::nothrow) Narrow(inputs_);
        if (copy) copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
    int32_t inputs_;
};

class NarrowCreator final : public IPluginCreator {
public:
    const char* getPluginName() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override {
        auto* plugin = new (std::nothrow) Narrow;
        if (plugin) plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }
    IPluginV2* deserializePlugin(const char*, const void* data, size_t size) noexcept override {
        int32_t ins = 0;
        if (!data || size != sizeof(ins)) return nullptr;
        memcpy(&ins, data, size);
        if (ins != 2 && ins != 3) return nullptr;
        auto* plugin = new (std::nothrow) Narrow(ins);
        if (plugin) plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }

private:
    std::string ns_;
    PluginFieldCollection fields_{0, nullptr};
};

REGISTER_TENSORRT_PLUGIN(NarrowCreator);
} // namespace yolo_narrow
