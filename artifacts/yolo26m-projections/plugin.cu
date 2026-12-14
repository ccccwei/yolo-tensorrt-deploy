#include <cuda_runtime.h>
#include <NvInfer.h>
#include <new>
#include <string>
#include <cstring>
#include "projection.cu"
extern "C" int run_k2(const void*,const void*,void*,cudaStream_t,int);

namespace yolo_projection {
using namespace nvinfer1;

constexpr char kPlugin[] = "YoloProjection";
constexpr char kVersion[] = "1";
struct Shape { int first, side, second, weights, out, stride; };
constexpr Shape specs[] = {
    {64,320,0,9*128*64+128,128,2},
    {192,160,0,192*256+256,256,1},
    {384,80,0,384*512+512,512,1},
    {128,160,64,192*256+256,256,1}
};
bool feature(const PluginTensorDesc& d, int c, int s) {
    return d.type==DataType::kHALF && d.format==TensorFormat::kHWC8 && d.dims.nbDims==4
        && d.dims.d[0]==1 && d.dims.d[1]==c && d.dims.d[2]==s && d.dims.d[3]==s;
}
bool packed(const PluginTensorDesc& d,int n) {
    return d.type==DataType::kHALF && d.format==TensorFormat::kLINEAR && d.dims.nbDims==1 && d.dims.d[0]==n;
}
class Projection final : public IPluginV2DynamicExt {
public:
    const char* getPluginType() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType* types, int32_t) const noexcept override { return types[0]; }
    DimsExprs getOutputDimensions(int32_t index, const DimsExprs* in, int32_t count, IExprBuilder& b) noexcept override {
        if (index!=0 || (count!=2 && count!=3) || in[0].nbDims!=4 || in[1].nbDims!=1) return {};
        for (auto v: specs) {
            if (in[0].d[1]->getConstantValue()!=v.first || in[1].d[0]->getConstantValue()!=v.weights
                || count!=(v.second ? 3:2)) continue;
            auto d=in[0];
            d.d[1]=b.constant(v.out);
            d.d[2]=d.d[3]=b.constant(v.side/v.stride);
            return d;
        }
        return {};
    }
    bool supportsFormatCombination(int32_t pos,const PluginTensorDesc* d,int32_t ins,int32_t outs) noexcept override {
        if (outs!=1 || pos<0 || pos>ins) return false;
        for(auto v:specs){
            if(ins!=(v.second?3:2) || !feature(d[0],v.first,v.side)) continue;
            if(pos>=1 && !packed(d[1],v.weights)) continue;
            if(ins==3 && pos>=2 && !feature(d[2],v.second,v.side)) continue;
            if(pos<ins || feature(d[ins],v.out,v.side/v.stride)) return true;
        }
        return false;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t ins, const DynamicPluginTensorDesc*, int32_t) noexcept override {
        inputs_ = ins;
    }
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* input,
                    void* const* output, void*, cudaStream_t stream) noexcept override {
        for (auto v:specs) {
            if (inputs_!=(v.second?3:2) || !feature(in[0],v.first,v.side) || !packed(in[1],v.weights)
                || (v.second && !feature(in[2],v.second,v.side)) || !feature(out[0],v.out,v.side/v.stride)) continue;
            const auto x=input[0],w=input[1];
            auto y=output[0];
            if (v.stride==2) return run_k2(x,w,y,stream,0);
            if (v.first==192) return projection::invoke<192,256,64,256,32,64,32,2>(x,w,y,stream);
            if (v.first==384) return projection::invoke<384,512,64,256,32,64,32,2>(x,w,y,stream);
            if (v.second) return projection::invoke<192,256,64,256,32,64,32,2,128>(x,w,y,stream,input[2]);
        }
        return 1;
    }
    explicit Projection(int32_t inputs = 0) : inputs_(inputs) {}
    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return sizeof(inputs_); }
    void serialize(void* buffer) const noexcept override { memcpy(buffer, &inputs_, sizeof(inputs_)); }
    Projection* clone() const noexcept override {
        auto* copy = new (std::nothrow) Projection(inputs_);
        if (copy) copy->setPluginNamespace(getPluginNamespace());
        return copy;
    }
    void destroy() noexcept override { delete this; }

private:
    std::string ns_;
    int32_t inputs_;
};

class ProjectionCreator final : public IPluginCreator {
public:
    const char* getPluginName() const noexcept override { return kPlugin; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override {
        auto* plugin = new (std::nothrow) Projection;
        if (plugin) plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }
    IPluginV2* deserializePlugin(const char*, const void* data, size_t size) noexcept override {
        int32_t ins = 0;
        if (!data || size != sizeof(ins)) return nullptr;
        memcpy(&ins, data, size);
        if (ins != 2 && ins != 3) return nullptr;
        auto* plugin = new (std::nothrow) Projection(ins);
        if (plugin) plugin->setPluginNamespace(getPluginNamespace());
        return plugin;
    }

private:
    std::string ns_;
    PluginFieldCollection fields_{0, nullptr};
};

REGISTER_TENSORRT_PLUGIN(ProjectionCreator);
} // namespace yolo_projection
