#include <NvInfer.h>
#include <new>
#include <string>
#include "kernel.cuh"

namespace yolo_front {
using namespace nvinfer1;
constexpr char kPlugin[] = "YoloFront";
constexpr char kVersion[] = "1";

bool valid(int pos, const PluginTensorDesc &t) {
    if (t.type != DataType::kHALF)
        return false;
    if (pos == 1 || pos == 2)
        return t.format == TensorFormat::kLINEAR && t.dims.nbDims == 1 &&
               t.dims.d[0] == (pos == 1 ? 16512 : 4160);
    return t.format == TensorFormat::kHWC8 && t.dims.nbDims == 4 && t.dims.d[0] == 1 &&
           t.dims.d[1] == (pos <= 3 ? 128 : 32) && t.dims.d[2] == 160 && t.dims.d[3] == 160;
}
class Front final : public IPluginV2DynamicExt {
public:
    const char *getPluginType() const noexcept override { return kPlugin; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 3; }
    DataType getOutputDataType(int32_t, const DataType *in, int32_t) const noexcept override { return in[0]; }
    DimsExprs getOutputDimensions(int32_t index, const DimsExprs *in, int32_t count,
                                  IExprBuilder &b) noexcept override {
        if (count != 3 || index < 0 || index >= 3 || in[0].nbDims != 4 || in[1].nbDims != 1 ||
            in[2].nbDims != 1)
            return {};
        auto result = in[0];
        result.d[1] = b.constant(index ? 32 : 128);
        return result;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc *d, int32_t ins,
                                   int32_t outs) noexcept override {
        return ins == 3 && outs == 3 && pos >= 0 && pos < 6 && valid(pos, d[pos]);
    }
    void configurePlugin(const DynamicPluginTensorDesc *, int32_t, const DynamicPluginTensorDesc *,
                         int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc *, int32_t, const PluginTensorDesc *,
                            int32_t) const noexcept override {
        return 0;
    }
    int32_t enqueue(const PluginTensorDesc *in, const PluginTensorDesc *out, const void *const *x,
                    void *const *y, void *, cudaStream_t stream) noexcept override {
        for (int i = 0; i < 3; ++i)
            if (!valid(i, in[i]) || !valid(i + 3, out[i]))
                return 1;
        return front::launch<64, 32, 64, 2, 32, 64>(
            static_cast<const uint4 *>(x[0]), static_cast<const uint4 *>(x[1]),
            static_cast<const uint4 *>(x[2]), static_cast<uint4 *>(y[0]), static_cast<uint4 *>(y[1]),
            static_cast<uint4 *>(y[2]), stream);
    }
    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void *) const noexcept override {}
    Front *clone() const noexcept override {
        auto *copy = new (std::nothrow) Front;
        if (copy)
            copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
};
class FrontCreator final : public IPluginCreator {
public:
    const char *getPluginName() const noexcept override { return kPlugin; }
    const char *getPluginVersion() const noexcept override { return kVersion; }
    const char *getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char *ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection *getFieldNames() noexcept override { return &fields_; }
    IPluginV2 *createPlugin(const char *, const PluginFieldCollection *) noexcept override {
        auto *obj = new (std::nothrow) Front;
        if (obj)
            obj->setPluginNamespace(getPluginNamespace());
        return obj;
    }
    IPluginV2 *deserializePlugin(const char *name, const void *, size_t size) noexcept override {
        return size ? nullptr : createPlugin(name, nullptr);
    }

private:
    std::string ns_;
    PluginFieldCollection fields_{0, nullptr};
};
REGISTER_TENSORRT_PLUGIN(FrontCreator);
} // namespace yolo_front
