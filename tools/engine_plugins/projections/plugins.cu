#include "gemm.cuh"
#include <NvInfer.h>
#include <array>
#include <cstring>
#include <cuda_runtime.h>
#include <new>
#include <string>
extern "C" int run_k2(const void *, const void *, void *, cudaStream_t, int);

namespace yolo_projection {
using namespace nvinfer1;

template <bool Dual> constexpr const char *kPlugin = Dual ? "YoloDual" : "YoloProjection";
constexpr char kVersion[] = "1";
// Inputs are always [feature, coefficients, optional second feature].
// The second feature, when present, already has the output resolution.
struct Shape {
    int first, side, second, weights, out, outSide;
};
template <bool Dual> constexpr auto shapes() {
    if constexpr (Dual)
        return std::array<Shape, 3>{{{512, 40, 0, 256 * 256 + 256, 128, 40},
                                     {128, 160, 0, 64 * 64 + 64, 32, 160},
                                     {256, 80, 0, 128 * 128 + 128, 64, 80}}};
    else
        return std::array<Shape, 15>{{
            {256, 80, 128, 384 * 512 + 512, 512, 80},   // model.4/cv2
            {256, 80, 0, 256 * 256 + 256, 256, 80},     // model.4/cv1
            {128, 40, 128, 256 * 256 + 256, 256, 40},   // model.{6,13,19}/m.0/cv3
            {512, 20, 512, 1024 * 512 + 512, 512, 40},  // model.11 to model.13/cv1
            {512, 40, 256, 768 * 512 + 512, 512, 40},   // model.{6,13,19}/cv2
            {256, 40, 512, 768 * 512 + 512, 512, 40},   // model.19/cv1
            {256, 80, 128, 384 * 256 + 256, 256, 80},   // model.16/cv2
            {64, 80, 64, 128 * 128 + 128, 128, 80},     // model.16/m.0/cv3
            {64, 320, 0, 9 * 128 * 64 + 128, 128, 160}, // K2, stride 2
            {192, 160, 0, 192 * 256 + 256, 256, 160},   // K13, materialized input (ablation)
            {384, 80, 0, 384 * 512 + 512, 512, 80},     // K25
            {128, 160, 64, 192 * 256 + 256, 256, 160},  // K13
            {128, 160, 0, 128 * 128 + 128, 128, 160},   // K3
            {32, 160, 32, 64 * 64 + 64, 64, 160},       // K12
            {512, 40, 512, 1024 * 256 + 256, 256, 80}   // K84-K86
        }};
}
bool feature(const PluginTensorDesc &d, int c, int s) {
    return d.type == DataType::kHALF && d.format == TensorFormat::kHWC8 && d.dims.nbDims == 4 &&
           d.dims.d[0] == 1 && d.dims.d[1] == c && d.dims.d[2] == s && d.dims.d[3] == s;
}
bool packed(const PluginTensorDesc &d, int n) {
    return d.type == DataType::kHALF && d.format == TensorFormat::kLINEAR && d.dims.nbDims == 1 &&
           d.dims.d[0] == n;
}
template <bool Dual> class Projection final : public IPluginV2DynamicExt {
public:
    const char *getPluginType() const noexcept override { return kPlugin<Dual>; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return Dual ? 2 : 1; }
    DataType getOutputDataType(int32_t, const DataType *types, int32_t) const noexcept override {
        return types[0];
    }
    DimsExprs getOutputDimensions(int32_t index, const DimsExprs *in, int32_t count,
                                  IExprBuilder &b) noexcept override {
        if (index < 0 || index >= getNbOutputs() || (count != 2 && count != 3) || in[0].nbDims != 4 ||
            in[1].nbDims != 1)
            return {};
        for (const auto &v : shapes<Dual>()) {
            if (in[0].d[1]->getConstantValue() != v.first || in[0].d[2]->getConstantValue() != v.side ||
                in[0].d[3]->getConstantValue() != v.side || in[1].d[0]->getConstantValue() != v.weights ||
                count != (v.second ? 3 : 2))
                continue;
            auto d = in[0];
            d.d[1] = b.constant(v.out);
            d.d[2] = d.d[3] = b.constant(v.outSide);
            return d;
        }
        return {};
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc *d, int32_t ins,
                                   int32_t outs) noexcept override {
        if (outs != getNbOutputs() || pos < 0 || pos >= ins + outs)
            return false;
        for (const auto &v : shapes<Dual>()) {
            if (ins != (v.second ? 3 : 2) || !feature(d[0], v.first, v.side))
                continue;
            if (pos >= 1 && !packed(d[1], v.weights))
                continue;
            if (ins == 3 && pos >= 2 && !feature(d[2], v.second, v.outSide))
                continue;
            if (pos < ins || feature(d[pos], v.out, v.outSide))
                return true;
        }
        return false;
    }
    void configurePlugin(const DynamicPluginTensorDesc *, int32_t ins, const DynamicPluginTensorDesc *,
                         int32_t) noexcept override {
        inputs_ = ins;
    }
    size_t getWorkspaceSize(const PluginTensorDesc *, int32_t, const PluginTensorDesc *,
                            int32_t) const noexcept override {
        return 0;
    }
    int32_t enqueue(const PluginTensorDesc *in, const PluginTensorDesc *out, const void *const *input,
                    void *const *output, void *, cudaStream_t stream) noexcept override {
        for (const auto &v : shapes<Dual>()) {
            if (inputs_ != (v.second ? 3 : 2) || !feature(in[0], v.first, v.side) ||
                !packed(in[1], v.weights) || (v.second && !feature(in[2], v.second, v.outSide)) ||
                !feature(out[0], v.out, v.outSide))
                continue;
            const auto x = input[0], w = input[1];
            auto y = output[0];
            if constexpr (Dual) {
                if (!feature(out[1], v.out, v.outSide))
                    return 1;
                if (v.first == 512)
                    return projection::invoke<256, 256, 64, 128, 32, 32, 32, 3, 0, true>(x, w, y, stream,
                                                                                         nullptr, output[1]);
                if (v.first == 256)
                    return projection::invoke<128, 128, 64, 128, 32, 32, 32, 3, 0, true>(x, w, y, stream,
                                                                                         nullptr, output[1]);
                return projection::invoke<64, 64, 128, 64, 32, 32, 32, 2, 0, true>(x, w, y, stream, nullptr,
                                                                                   output[1]);
            } else {
                if (v.outSide == 40) {
                    if (v.side == 20)
#ifdef YOLO_TUNE_PYRAMID
                        return projection::invoke<1024, 512, 128, 256, 64, 64, 32, 4, 512>(x, w, y, stream,
                                                                                           input[2]);
#else
                        return projection::invoke<1024, 512, 64, 128, 64, 32, 32, 3, 512>(x, w, y, stream,
                                                                                          input[2]);
#endif
                    if (v.first == 128)
                        return projection::invoke<256, 256, 64, 128, 32, 32, 32, 3, 128>(x, w, y, stream,
                                                                                         input[2]);
#ifdef YOLO_TUNE_JOINS
                    if (v.first == 512)
                        return projection::invoke<768, 512, 128, 128, 32, 64, 32, 2, 512>(x, w, y, stream,
                                                                                          input[2]);
                    return projection::invoke<768, 512, 128, 128, 32, 64, 32, 2, 256>(x, w, y, stream,
                                                                                      input[2]);
#else
                    if (v.first == 512)
                        return projection::invoke<768, 512, 64, 256, 64, 32, 32, 2, 512>(x, w, y, stream,
                                                                                         input[2]);
                    return projection::invoke<768, 512, 64, 256, 64, 32, 32, 2, 256>(x, w, y, stream,
                                                                                     input[2]);
#endif
                }
                if (v.first == 256 && !v.second)
#ifdef YOLO_TUNE_PYRAMID
                    return projection::invoke<256, 256, 128, 256, 64, 128, 32, 2>(x, w, y, stream);
#else
                    return projection::invoke<256, 256, 64, 256, 32, 64, 32, 2>(x, w, y, stream);
#endif
                if (v.first == 256 && v.out == 512)
#ifdef YOLO_TUNE_EXITS
                    return projection::invoke<384, 512, 128, 256, 64, 128, 32, 2, 256>(x, w, y, stream,
                                                                                       input[2]);
#else
                    return projection::invoke<384, 512, 64, 256, 32, 64, 32, 2, 256>(x, w, y, stream,
                                                                                     input[2]);
#endif
                if (v.first == 256)
#ifdef YOLO_TUNE_PYRAMID
                    return projection::invoke<384, 256, 128, 256, 64, 128, 32, 2, 256>(x, w, y, stream,
                                                                                       input[2]);
#else
                    return projection::invoke<384, 256, 64, 256, 32, 64, 32, 2, 256>(x, w, y, stream,
                                                                                     input[2]);
#endif
                if (v.first == 64 && v.second == 64)
                    return projection::invoke<128, 128, 64, 128, 32, 32, 32, 3, 64>(x, w, y, stream,
                                                                                    input[2]);
                if (v.first == 512)
#ifdef YOLO_TUNE_PYRAMID
                    return projection::invoke<1024, 256, 256, 256, 64, 64, 32, 2, 512>(x, w, y, stream,
                                                                                       input[2]);
#else
                    return projection::invoke<1024, 256, 128, 128, 64, 64, 32, 3, 512>(x, w, y, stream,
                                                                                       input[2]);
#endif
                if (v.side == 320)
                    return run_k2(x, w, y, stream, 0);
                if (v.first == 192)
                    return projection::invoke<192, 256, 64, 256, 32, 64, 32, 2>(x, w, y, stream);
                if (v.first == 384)
                    return projection::invoke<384, 512, 64, 256, 32, 64, 32, 2>(x, w, y, stream);
                if (v.first == 32)
                    return projection::invoke<64, 64, 128, 64, 32, 32, 32, 2, 32>(x, w, y, stream, input[2]);
                if (v.first == 128 && !v.second)
                    return projection::invoke<128, 128, 64, 128, 32, 32, 32, 3>(x, w, y, stream);
                if (v.second)
#ifdef YOLO_TUNE_EXITS
                    return projection::invoke<192, 256, 128, 256, 64, 128, 32, 2, 128>(x, w, y, stream,
                                                                                       input[2]);
#else
                    return projection::invoke<192, 256, 64, 256, 32, 64, 32, 2, 128>(x, w, y, stream,
                                                                                     input[2]);
#endif
            }
        }
        return 1;
    }
    explicit Projection(int32_t inputs = 0) : inputs_(inputs) {}
    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return sizeof(inputs_); }
    void serialize(void *buffer) const noexcept override { memcpy(buffer, &inputs_, sizeof(inputs_)); }
    Projection *clone() const noexcept override {
        auto *copy = new (std::nothrow) Projection(inputs_);
        if (copy)
            copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
    int32_t inputs_;
};

template <bool Dual> class ProjectionCreator final : public IPluginCreator {
public:
    const char *getPluginName() const noexcept override { return kPlugin<Dual>; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection *getFieldNames() noexcept override { return &fields_; }
    IPluginV2 *createPlugin(const char *, const PluginFieldCollection *) noexcept override {
        auto *plugin = new (std::nothrow) Projection<Dual>;
        if (plugin)
            plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }
    IPluginV2 *deserializePlugin(const char *, const void *data, size_t size) noexcept override {
        int32_t ins = 0;
        if (!data || size != sizeof(ins))
            return nullptr;
        memcpy(&ins, data, size);
        if (ins != 2 && (Dual || ins != 3))
            return nullptr;
        auto *plugin = new (std::nothrow) Projection<Dual>(ins);
        if (plugin)
            plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }

private:
    std::string ns_;
    PluginFieldCollection fields_{0, nullptr};
};

using SingleCreator = ProjectionCreator<false>;
using DualCreator = ProjectionCreator<true>;
REGISTER_TENSORRT_PLUGIN(SingleCreator);
REGISTER_TENSORRT_PLUGIN(DualCreator);
} // namespace yolo_projection
