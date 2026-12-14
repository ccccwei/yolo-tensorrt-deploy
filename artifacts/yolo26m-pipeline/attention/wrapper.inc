
using namespace nvinfer1;
enum Kind { Pe, Slice, Join512, Join768 };
template<Kind K> constexpr const char* kPluginName = K==Pe ? "YoloPeAdd20" :
    K==Slice ? "YoloAttentionSlice" : K==Join512 ? "YoloAttentionJoin512" : "YoloAttentionJoin768";
constexpr char kVersion[]="1";

// Slice returns the upper 256 channels. Both exit forms reread the
// original 512-channel tensor and append the transformed branch.
__global__ void slice(const uint4* __restrict__ x, uint4* y) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    y[i] = x[(i/32)*64+32+i%32];
}
template<int Groups>
__global__ void join(const uint4* __restrict__ x,const uint4* __restrict__ z, uint4* y) {
    int i=blockIdx.x*blockDim.x + threadIdx.x;
    int pixel=i/(Groups*32), c=i%(Groups*32);
    y[i] = c<(Groups-1)*32 ? x[pixel*64+c] : z[pixel*32+c%32];
}
bool image(const PluginTensorDesc& d,int c,TensorFormat fmt=TensorFormat::kHWC8){
    return d.type==DataType::kHALF && d.format==fmt && d.dims.nbDims==4 && d.dims.d[0]==1
        && d.dims.d[1]==c && d.dims.d[2]==20 && d.dims.d[3]==20;
}
template<Kind K> class Grid final : public IPluginV2DynamicExt {
    static constexpr int inputs = K==Pe ? 3 : K==Slice ? 1 : 2;
    static constexpr int channels = K==Join512 ? 512 : K==Join768 ? 768 : 256;
    static bool valid(int pos, const PluginTensorDesc& t){
        if(pos==inputs) return image(t,channels);
        if(pos==0) return image(t,K==Pe?256:512);
        if constexpr (K==Pe){
            if(pos==1) return t.type==DataType::kHALF && t.format==TensorFormat::kLINEAR &&
                 t.dims.nbDims==2 && t.dims.d[0]==10 && t.dims.d[1]==256;
            return image(t,256,TensorFormat::kLINEAR);
        }
        return image(t,256);
    }
public:
    const char* getPluginType() const noexcept override {return kPluginName<K>;}
    const char* getPluginVersion() const noexcept override {return kVersion;}
    const char* getPluginNamespace() const noexcept override {return ns_.c_str();}
    void setPluginNamespace(const char* ns) noexcept override {ns_=ns;}
    int32_t getNbOutputs() const noexcept override {return 1;}
    DataType getOutputDataType(int32_t, const DataType* types, int32_t) const noexcept override {return types[0];}
    DimsExprs getOutputDimensions(int32_t index,const DimsExprs* in,int32_t count,IExprBuilder& b) noexcept override {
        if(index || count!=inputs || in[0].nbDims!=4)return {};
        auto result=in[0];result.d[1]=b.constant(channels);
        return result;
    }
    bool supportsFormatCombination(int32_t pos,const PluginTensorDesc* d,int32_t ins,int32_t outs) noexcept override {
        return ins==inputs && outs==1 && pos>=0 && pos<=inputs && valid(pos,d[pos]);
    }
    void configurePlugin(const DynamicPluginTensorDesc*,int32_t,const DynamicPluginTensorDesc*,int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*,int32_t,const PluginTensorDesc*,int32_t) const noexcept override {return 0;}
    int32_t enqueue(const PluginTensorDesc* in,const PluginTensorDesc* out,const void* const* x,
                    void* const* y,void*,cudaStream_t stream) noexcept override {
        for(int i=0;i<inputs;i++) if(!valid(i,in[i]))return 1;
        if(!valid(inputs,out[0]))return 1;
        if constexpr(K==Pe) positional<32><<<dim3(5,5,8),64,0,stream>>>(
            static_cast<const half2*>(x[0]),static_cast<const half2*>(x[1]),
            static_cast<const half2*>(x[2]),static_cast<half2*>(y[0]));
        else if constexpr(K==Slice) slice<<<100,128,0,stream>>>(static_cast<const uint4*>(x[0]),static_cast<uint4*>(y[0]));
        else join<channels/256><<<100*(channels/256),128,0,stream>>>(
            static_cast<const uint4*>(x[0]),static_cast<const uint4*>(x[1]),static_cast<uint4*>(y[0]));
        return cudaPeekAtLastError()==cudaSuccess?0:1;
    }
