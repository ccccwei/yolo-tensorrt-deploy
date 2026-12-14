from pathlib import Path
d=Path(__file__).parent
p=d.parent.parent/'yolo26m-fusion/mid'
s=Path('tools/engine_plugins/fuse_mid.py').read_text()
s=s.replace('eight 64-channel model.4/model.16','twelve 128-channel model.6/model.13/model.19').replace('YoloMid','YoloWide').replace('"Mid"','"Wide"').replace('64, 64,','128, 128,').replace('64,64,','128,128,').replace('(64,)','(128,)').replace('bias [64]','bias [128]').replace('2, 8, 32, 8','4, 16, 32, 8').replace('np.arange(64)','np.arange(128)').replace('for layer in (4, 16)','for layer in (6, 13, 19)').replace('input half','group of 32 inputs')
(d/'fuse_wide.py').write_text(s)
s=(p/'check_mid.py').read_text().replace('YoloMid','YoloWide').replace('64, 80, 80','128, 40, 40').replace('80, 80, 64','40, 40, 128').replace('    block, residual = divmod(kernel - (15 if kernel < 80 else 83), 2)','    layer, start = (6, 22) if kernel<26 else (13,63) if kernel<67 else (19,80)\n    block, residual = divmod(kernel - start, 2)').replace('{4 if kernel < 80 else 16}','{layer}').replace('"ptail.onnx", "engines/ptail.layers.json", "engines/ptail.cache"','"optimized.onnx", "optimized.layers.json", "optimized.cache"').replace('(*range(15, 19), *range(83, 87))','(*range(22,26), *range(63,67), *range(80,84))').replace('eight 64-channel','twelve 128-channel')
(d/'check_wide.py').write_text(s)
s=(p/'bench.py').read_text().replace('check_mid','check_wide').replace('fuse_mid','fuse_wide').replace('80, 64, 64','40, 128, 128').replace('819200','409600').replace('yolo26m-projections','yolo26m-fusion/selected').replace('ptail.onnx','optimized.onnx').replace('engines/ptail.layers.json','optimized.layers.json').replace('engines/ptail.cache','optimized.cache').replace('[15,16]','[22,23]').replace('runmid','runwide')
(d/'bench.py').write_text(s)
s=(p/'start.cu').read_text().replace('yolo_mid','yolo_wide').replace('YoloMid','YoloWide').replace('eight 80x80x64','twelve 40x40x128')
(d/'start.cu').write_text(s)
s=(p/'kernel.cuh').read_text().replace('x * 8 +','x * 16 +').replace('80','40').replace('64/N','128/N').replace('Y%(M/8)==0 && 64%N','Y%(M/8)==0 && 128%N').replace('(X+2)*8','(X+2)*16').replace('+row)*8','+row)*16').replace('X*8*(Y+2)','X*16*(Y+2)').replace('sx=t/8%X, sy=t/(X*8), c=t%8','sx=t/16%X, sy=t/(X*16), c=t%16').replace('x0+sx)*8','x0+sx)*16').replace('(Y+2)*16','(Y+2)*32').replace('t/8%2','t/16%2').replace('sy=t/16, c=t%8','sy=t/32, c=t%16').replace('40+ix)*8','40+ix)*16').replace('step<18','step<36').replace('tap=Order==0? step/2: step%9, block=Order==0? step%2:step/9','tap=step%9, block=step/9').replace('(tap*2+block)*8','(tap*4+block)*16').replace('w+4608','w+18432').replace('runmid','runwide')
s=s.replace('    asm volatile("cp.async.wait_group 0;" ::: "memory");', '''    constexpr int Stages=Order;
    extern __shared__ uint4 ring[];
    auto fetch = [&](int step){
        #pragma unroll
        for(int j=0; j<512; j+=NT) {
            int t=tx+j;
            if(t<512)copy16(ring+(step%Stages)*512+t,w+(step%9*4+step/9)*512+t,true);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if constexpr(Stages>0) {
        #pragma unroll
        for(int i=0;i<Stages-1;++i)fetch(i);
    } else asm volatile("cp.async.wait_group 0;" ::: "memory");'''.replace('step%Stages','step%(Stages?Stages:1)'))
s=s.replace('        uint4 b[N/8];','''        if constexpr(Stages>0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(Stages-2) : "memory");
            __syncthreads();
            if(step+Stages-1<36)fetch(step+Stages-1);
            else asm volatile("cp.async.commit_group;" ::: "memory");
        }
        uint4 b[N/8];''')
s=s.replace('for(int n=0;n<N/8;++n)b[n]=w[(((tap*4+block)*16+wn/8+n)*32)+lane];','''for(int n=0;n<N/8;++n) {
            if constexpr(Stages>0)b[n]=ring[(step%Stages)*512+(wn/8+n)*32+lane];
            else b[n]=w[(((tap*4+block)*16+wn/8+n)*32)+lane];
        }''')
s=s.replace('32,0,stream','32,O*8192,stream')
i=s.index('    case 0:')
j=s.index('    default:')
s=s[:i]+''.join(f'    case {i}: RUN({x},{y},{m},{n},{o});\n' for i,(x,y,m,n,o) in enumerate([(8,8,32,32,0),(8,8,64,32,0),(8,8,32,64,0),(8,8,16,32,0),(8,8,16,64,0),(8,8,32,32,2),(8,8,32,32,3),(8,8,64,32,3),(8,8,32,64,3),(8,8,16,32,3),(8,8,16,64,3),(8,4,32,32,0),(8,4,16,32,0)]))+s[j:]
(d/'kernel.cuh').write_text(s)
(d/'sweep.cu').write_text((d/'start.cu').read_text()+s+'\n}\n')
