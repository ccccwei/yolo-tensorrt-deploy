from pathlib import Path
s=Path('projection.cu').read_text()
s=s.replace('int Split=0>', 'int Split=0,bool Dual=false>')
s=s.replace('K,S,Split>', 'K,S,Split,Dual>')
s=s.replace('const uint4* other) {','const uint4* other, uint4* second) {')
s=s.replace('const void* other=nullptr) {','const void* other=nullptr,void* second=nullptr) {')
s=s.replace('(const uint4*)other);','(const uint4*)other,(uint4*)second);')
s=s.replace('x+=r0*((Split ? Split : I)/8);','''if constexpr(Dual)x+=r0*16+8;
    else x+=r0*((Split ? Split : I)/8);''')
s=s.replace('if constexpr(Split){','''if constexpr(Dual)input<BM,K,nt,128>(a,x,step);
        else if constexpr(Split){''')
s=s.replace('I==192?25600:6400','I==384?6400:25600')
s=s.replace('            y[(r0+wm+r*8+lane/4)*(O/8)+(c0+wn)/8+n*4+lane%4]=make_uint4(val[0],val[1],val[2],val[3]);','''            const auto vec=make_uint4(val[0],val[1],val[2],val[3]);
            const int row=r0+wm+r*8+lane/4;
            if constexpr(Dual){
                static_assert(I==64 && O==64 && !Split);
                uint4* dest=(c0+wn+32*n==0) ? y : second;
                dest[row*4+lane%4]=vec;
            } else y[row*(O/8)+(c0+wn)/8+n*4+lane%4]=vec;''')
Path('gemm.cuh').write_text(s)
s=Path('plugin.cu').read_text().replace('#include "projection.cu"','#include "gemm.cuh"')
s=s.replace('{128,160,64,192*256+256,256,1}', '''{128,160,64,192*256+256,256,1},
    {128,160,0,128*128+128,128,1},
    {32,160,32,64*64+64,64,1}''')
s=s.replace('            if (v.second) return projection::invoke', '''            if (v.first==32) return projection::invoke<64,64,128,64,32,32,32,2,32>(x,w,y,stream,input[2]);
            if (v.first==128 && !v.second) return projection::invoke<128,128,64,128,32,32,32,3>(x,w,y,stream);
            if (v.second) return projection::invoke''')
dual=s[s.index('namespace yolo_projection'):]
dual=dual.replace('yolo_projection','yolo_dual').replace('Projection','Dual')
dual=dual[:dual.index('struct Shape')]+dual[dual.index('bool feature'):]
dual=dual.replace('getNbOutputs() const noexcept override { return 1; }','getNbOutputs() const noexcept override { return 2; }')
dual=dual[:dual.index('        if (index!=')] + '''        if (index<0 || index>1 || count!=2 || in[0].nbDims!=4 || in[1].nbDims!=1) return {};
        auto d=in[0];
        d.d[1]=b.constant(32);
        return d;
    }
    bool supportsFormatCombination(int32_t pos,const PluginTensorDesc* d,int32_t ins,int32_t outs) noexcept override {
        if (ins!=2 || outs!=2 || pos<0 || pos>3) return false;
        return pos==1 ? packed(d[1],4160) : feature(d[pos],pos==0 ? 128 : 32,160);
    }
''' + dual[dual.index('    void configurePlugin'):]
dual=dual[:dual.index('        for (auto v:specs)')] + '''        if (inputs_!=2 || !feature(in[0],128,160) || !packed(in[1],4160)
            || !feature(out[0],32,160) || !feature(out[1],32,160)) return 1;
        return projection::invoke<64,64,128,64,32,32,32,2,0,true>(input[0],input[1],output[0],stream,nullptr,output[1]);
    }
''' + dual[dual.index('    explicit Dual'):]
dual=dual.replace('if (ins != 2 && ins != 3)','if (ins != 2)')
Path('inner.cu').write_text(s+'\n'+dual)
