from pathlib import Path
d=Path("tools/engine_plugins/projections")
o=Path("artifacts/yolo26m-fusion")
s=(o/'gemm.before').read_text()
s=s.replace('// A 40x40 site maps to four distinct outputs in the 80x80 skip tensor.', '''// Both neck joins are nearest-neighbor expansions by 2 in each axis.''')
s=s.replace('__device__ __forceinline__ int expanded','template<int Side> __device__ __forceinline__ int expanded')
s=s.replace('(src / 40 * 2 + sub / 2) * 80 + src % 40 * 2 + sub % 2;', '(src / Side * 2 + sub / 2) * (Side * 2) + src % Side * 2 + sub % 2;')
s=s.replace('expanded(r0 + row)','expanded<O==512 ? 20 : 40>(r0 + row)').replace('expanded(pixel)','expanded<O==512 ? 20 : 40>(pixel)')
s=s.replace('(O == 64 || O == 128)','(O == 64 || O == 128 || O == 256)')
s=s.replace('    constexpr int sites = (I >= 384 || (I == 128 && (Dual || Split))) ? 6400 : 25600;', '''    constexpr int sites = (I == 768 || (I == 1024 && O == 512) || (I == 256 && (Dual || Split)))
                             ? 1600 : (I >= 384 || I == 256 || (I == 128 && (Dual || Split))) ? 6400 : 25600;
    static_assert(sites%BM == 0);''')
s=s.replace('I == 384 || I == 1024','I == 256 || I == 384 || I == 768 || I == 1024')
(d/'gemm.cuh').write_text(s)
s=(o/'plugins.before').read_text()
s=s.replace('std::array<Shape, 2>', 'std::array<Shape, 3>').replace('{{128, 160','{{512, 40, 0, 256*256+256,128,40}, {128, 160')
s=s.replace('std::array<Shape, 9>{{','''std::array<Shape, 16>{{
            {256,80,128,384*512+512,512,80}, // model.4/cv2
            {256,80,0,256*256+256,256,80}, // model.4/cv1
            {128,40,128,256*256+256,256,40}, // model.{6,13,19}/m.0/cv3
            {512,20,512,1024*512+512,512,40}, // model.11 to model.13/cv1
            {512,40,256,768*512+512,512,40}, // model.{6,13,19}/cv2
            {256,40,512,768*512+512,512,40}, // model.19/cv1
            {256,40,0,256*256+256,256,40}, // for testing only, unused''')
s=s.replace('            {256,40,0,256*256+256,256,40}, // for testing only, unused\n','').replace('std::array<Shape, 16>', 'std::array<Shape, 15>')
s=s.replace('                if (v.first == 256)', '''                if (v.first == 512)
                    return projection::invoke<256,256,64,128,32,32,32,3,0,true>(x,w,y,stream,nullptr,output[1]);
                if (v.first == 256)''',1)
s=s.replace('            } else {\n                if (v.first == 256)', '''            } else {
                if (v.outSide==40) {
                    if(v.side==20) return projection::invoke<1024,512,64,128,64,32,32,3,512>(x,w,y,stream,input[2]);
                    if(v.first==128) return projection::invoke<256,256,64,128,32,32,32,3,128>(x,w,y,stream,input[2]);
                    if(v.first==512) return projection::invoke<768,512,64,128,32,64,32,3,512>(x,w,y,stream,input[2]);
                    return projection::invoke<768,512,64,128,32,64,32,3,256>(x,w,y,stream,input[2]);
                }
                if(v.first==256 && !v.second) return projection::invoke<256,256,64,256,32,64,32,2>(x,w,y,stream);
                if(v.first==256 && v.out==512) return projection::invoke<384,512,64,256,32,64,32,2,256>(x,w,y,stream,input[2]);
                if (v.first == 256)''')
(d/'plugins.cu').write_text(s)
