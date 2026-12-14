from pathlib import Path
d=Path(__file__).parent
s=(d/'sweep.cu').read_text().replace('constexpr int Stages=Order','constexpr int Stages=0')
i=s.index('    case 0:')
j=s.index('    default:')
s=s[:i]+''.join(f'    case {i}: RUN(8,8,{m},{n},{o});\n' for i,(m,n,o) in enumerate([(16,32,0),(16,32,1),(32,32,1),(32,16,0),(32,16,1),(64,16,0),(64,16,1),(16,32,2),(16,32,4),(16,32,5),(32,32,4),(32,32,5),(32,16,5)]))+s[j:]
s=s.replace('const int wx=warp/(128/N)%(X/8)*8, wy=warp/(128/N)/(X/8)*(M/8);','''const int wx=0;
    const int wi=Order%4==2?(warp%2+warp/8*2):Order%4==1?warp%(64/M):warp/(128/N);
    const int wy=wi*(M/8);''').replace('const int wn=warp%(128/N)*N;', '''const int wn=(Order%4==2?(warp/2)%4:Order%4==1?warp/(64/M):warp%(128/N))*N;''')
s=s.replace('const int base=((y0+wy)*40+x0+wx+row)*16+wn/8+col;','const int base=((y0+wy)*40+x0+wx+row)*16+(wn/32)*4+col;')
s=s.replace('    #pragma unroll\n    for(int step=0;step<36;', '    constexpr int U=Order>=4?9:36;\n    #pragma unroll U\n    for(int step=0;step<36;')
s=s.replace('    #pragma unroll\n    for(int n=0;n<N/32;n++){','''    if constexpr (N==16) {
        #pragma unroll
        for(int r=0;r<M/8;r++){
            auto idx=(base+r*640)*2+(wn/16)%2;
            uint2 extra=Residual?reinterpret_cast<const uint2*>(skip)[idx]:make_uint2(0,0);
            unsigned out[2];
            #pragma unroll
            for(int q=0;q<2;++q){
                half2 v=pairValue(acc[r/2][q][r%2]), shift=bias[wn/2+q*4+col];
                half2 add=pairValue(q?extra.y:extra.x);
                half2 val=__halves2half2(activate<Residual>(v.x,shift.x,add.x),activate<Residual>(v.y,shift.y,add.y));
                memcpy(out+q,&val,4);
            }
            reinterpret_cast<uint2*>(y)[idx]=make_uint2(out[0],out[1]);
        }
    }
    #pragma unroll
    for(int n=0;n<N/32;n++){''')
s=s.replace('32,O*8192,stream','32,0,stream')
(d/'direct.cu').write_text(s)
