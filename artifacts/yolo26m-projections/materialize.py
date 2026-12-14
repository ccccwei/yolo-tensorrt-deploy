from pathlib import Path
src=Path('tools/engine_plugins')
dest=src/'projections'
out=Path('artifacts/yolo26m-projections')
n=(src/'narrow.cu').read_text()
a=n.index('// Each row of 8 pixels')
b=n.index('class Narrow final')
t=(out/'side/tuned.cu').read_text()
assert t[t.index('class Narrow final'):]==n[b:]
(dest/'narrow_tuned.cuh').write_text(t[t.index('// The row starts'):t.index('class Narrow final')].rstrip()+'\n')
(src/'narrow.cu').write_text(n[:a]+'''#if defined(YOLO_NARROW_TUNED)
#include "projections/narrow_tuned.cuh"
#else
'''+n[a:b].rstrip()+''' 
#endif

'''.lstrip(' ')+n[b:])
s=(out/'k2/k2c.cu').read_text()
s=s.replace('        case 1:', '#ifdef YOLO_PROJECTION_SWEEP\n        case 1:').replace('        default:', '#endif\n        default:')
(dest/'stride2.cu').write_text(s)
s=(out/'neck.cuh').read_text()
s=s.replace('#include <cuda_runtime.h>', '#pragma once\n#include <cuda_runtime.h>\n#include <cstring>')
s=s.replace('template<int I,int O,int BM', '''// I/O are channels. BM x BN is the CTA tile, WM x WN the warp tile.
// K is a reduction step and S is the number of shared-memory stages.
// Split specifies the channel boundary between two physical input buffers.
template<int I,int O,int BM''',1)
s=s.replace('    if constexpr(neck)x', '''    // Dual reads only the non-zero half of a widened convolution.
    if constexpr(neck)x''')
s=s.replace('    constexpr int bytes=(BM+BN)*K*2*S;', '''    static_assert(I==64 || I==128 || I==192 || I==384 || I==1024);
    static_assert(Split%K==0 && Split<I);
    constexpr int bytes=(BM+BN)*K*2*S;''')
(dest/'gemm.cuh').write_text(s)
s=(out/'base.cu').read_text()
(dest/'sweep.cu').write_text('#include "gemm.cuh"\nnamespace projection {\n'+s[s.index('template<int I,int O>\nint run'):])
s=(out/'neck.cu').read_text().split('namespace yolo_dual {')[0].replace('"neck.cuh"','"gemm.cuh"')
s=s.replace('constexpr char kPlugin[] = "YoloProjection";','template<bool Dual> constexpr const char* kPlugin = Dual ? "YoloDual" : "YoloProjection";')
s=s.replace('return kPlugin;', 'return kPlugin<Dual>;')
s=s[:s.index('struct Shape')]+'''// Inputs are always [feature, coefficients, optional second feature].
// The second feature, when present, already has the output resolution.
struct Shape { int first, side, second, weights, out, outSide; };
constexpr Shape specs[] = {
    {64,320,0,9*128*64+128,128,160}, // K2, stride 2
    {192,160,0,192*256+256,256,160}, // K13, materialized input (ablation)
    {384,80,0,384*512+512,512,80}, // K25
    {128,160,64,192*256+256,256,160}, // K13
    {128,160,0,128*128+128,128,160}, // K3
    {32,160,32,64*64+64,64,160}, // K12
    {512,40,512,1024*256+256,256,80} // K84-K86
};
constexpr Shape dualSpec{128,160,0,64*64+64,32,160};
'''+s[s.index('bool feature'):]
s=s.replace('class Projection', 'template<bool Dual> class Projection')
s=s.replace('getNbOutputs() const noexcept override { return 1;', 'getNbOutputs() const noexcept override { return Dual ? 2 : 1;')
s=s.replace('if (index!=0 ||', 'if (index<0 || index>=getNbOutputs() ||')
s=s.replace('        for (auto v: specs) {', '''        if constexpr(Dual) {
            if(count!=2 || in[0].d[1]->getConstantValue()!=dualSpec.first || in[1].d[0]->getConstantValue()!=dualSpec.weights) return {};
            auto d=in[0];
            d.d[1]=b.constant(dualSpec.out);
            return d;
        }
        for (auto v: specs) {''')
s=s.replace('        if (outs!=1 || pos<0 || pos>ins) return false;', '''        if (outs!=getNbOutputs() || pos<0 || pos>=ins+outs) return false;
        if constexpr(Dual) return ins==2 && (pos==1 ? packed(d[1],dualSpec.weights) : feature(d[pos], pos==0 ? dualSpec.first : dualSpec.out,dualSpec.side));''')
s=s.replace('        for (auto v:specs) {','''        if constexpr(Dual) {
            if (inputs_!=2 || !feature(in[0],dualSpec.first,dualSpec.side) || !packed(in[1],dualSpec.weights)
                || !feature(out[0],dualSpec.out,dualSpec.side) || !feature(out[1],dualSpec.out,dualSpec.side)) return 1;
            return projection::invoke<64,64,128,64,32,32,32,2,0,true>(input[0],input[1],output[0],stream,nullptr,output[1]);
        }
        for (auto v:specs) {''')
s=s.replace('(v.first==512 ? 80 : v.side/v.stride)','v.outSide').replace('(v.first==512 ? 80 : v.side)','v.outSide').replace('v.stride==2','v.side==320')
s=s.replace('Projection;\n','Projection<Dual>;\n').replace('Projection(ins);','Projection<Dual>(ins);').replace('ins != 2 && ins != 3','ins != 2 && (Dual || ins != 3)')
s=s.replace('REGISTER_TENSORRT_PLUGIN(ProjectionCreator);','''using SingleCreator=ProjectionCreator<false>;
using DualCreator=ProjectionCreator<true>;
REGISTER_TENSORRT_PLUGIN(SingleCreator);
REGISTER_TENSORRT_PLUGIN(DualCreator);''')
(dest/'plugins.cu').write_text(s)
