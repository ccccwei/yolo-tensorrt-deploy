from pathlib import Path
d=Path(__file__).parent
p=Path('tools/engine_plugins/projections')
c=(d/'combined.cuh').read_text().replace('namespace funnel', 'namespace yolo_exit').replace('#pragma once\n','')
c=c.replace('template<int M,int N,int WM,int WN,int Stages,int H,int DN>\n__global__','template<int M,int N,int WM,int WN,int Stages,int H,int DN>\n__global__')
c=c[:c.index('template<int H,int M,int N,int WM,int WN,int S,int DN>')]
c=c.replace(' const U scratch',' // The 64x64 inner projection temporarily borrows the second pipeline slot.\n const U scratch')
c=c.replace(' asm volatile("cp.async.wait_group %0;"::"n"(Stages-1)', ' // First outer tile loads while the warps reduce the two 32-channel arms.\n asm volatile("cp.async.wait_group %0;"::"n"(Stages-1)')
c=c.replace(' U acc[WM', ' // Preserve the exact FP16 activation boundary. Process the 128 skip\n // channels first, then the two shared 32-channel groups.\n U acc[WM')
c=c.replace('extern __shared__','extern __shared__')
t=(p/'front.cu').read_text().replace('#include "front.cuh"','').replace('yolo_front','yolo_exit').replace('YoloFront','YoloExit160').replace('Front','Exit160')
c=t[:t.index('namespace yolo_exit')]+c+t[t.index('using namespace nvinfer1;'):]
c=c.replace('pos == 1 || pos == 2','pos == 3 || pos == 4').replace('pos == 1 ? 16512 : 4160','pos == 3 ? 4160 : 49408').replace('pos <= 3 ? 128 : 32','pos == 5 ? 256 : pos == 0 ? 128 : 32').replace('return 3;', 'return 1;')
c=c[:c.index('        if (count != 3')] + '''        if (count != 5 || index != 0 || in[0].nbDims != 4)
            return {};
        auto result = in[0];
        result.d[1] = b.constant(256);
        return result;
    }
''' + c[c.index('    bool supportsFormatCombination'):]
c=c.replace('ins == 3 && outs == 3','ins == 5 && outs == 1')
c=c[:c.index('        for (int i = 0; i < 3;')] + '''        for (int i=0; i<5; ++i)
             if(!valid(i,in[i])) return 1;
        if(!valid(5,out[0]))return 1;
        using P = Plan<64,256,32,64,2,64,32>;
        static_assert(P::total == 49152 && P::nt == 256);
        compute<64,256,32,64,2,64,32><<<400,P::nt,P::total,stream>>>(
             static_cast<const uint4*>(x[0]), static_cast<const uint4*>(x[1]),
             static_cast<const uint4*>(x[2]), static_cast<const uint4*>(x[3]),
             static_cast<const uint4*>(x[4]), static_cast<uint4*>(y[0]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
''' + c[c.index('    int32_t initialize()'):]
(p/'exit160.cu').write_text(c)
