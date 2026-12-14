from pathlib import Path
p=Path(__file__).parent
s=(p/'direct.cu').read_text().split('template<bool Residual>\nint run(')[0]
s=s.replace('template<bool Residual,int X,int Y,int M,int N,int Order>','template<bool Residual>').replace('void mid(', 'void wide(').replace('    // Warp covers', '    constexpr int X=8,Y=8,M=32,N=16;\n    // Warp covers')
s=s.replace('const int wi=Order%4==2?(warp%2+warp/8*2):Order%4==1?warp%(64/M):warp/(128/N);','const int wi=warp%(64/M);')
s=s.replace('const int wn=(Order%4==2?(warp/2)%4:Order%4==1?warp/(64/M):warp%(128/N))*N;', 'const int wn=warp/(64/M)*N;')
s=s[:s.index('    constexpr int Stages=')] + '''    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    // Complete the nine taps of each 32-channel group in tactic order.
    constexpr int U=Residual?9:36;
    #pragma unroll U
    for(int step=0;step<36;++step) {
        int tap=step%9, block=step/9;
        uint4 b[N/8];
        #pragma unroll
        for(int n=0;n<N/8;++n) b[n]=w[(((tap*4+block)*16+wn/8+n)*32)+lane];
''' + s[s.index('        #pragma unroll\n        for(int k=0;'):]
s=s[:s.index('    #pragma unroll\n    for(int n=0;n<N/32;')]+'}\n'
s=s.replace('    if constexpr (N==16) {','''    // Adjacent output tiles write the low/high halves of each 128-bit
    // vector. The static filter permutation puts these pairs in order.
    {''')
t=(p.parent.parent/'yolo26m-fusion/mid/mid.cu').read_text()
t=t[t.index('class Mid '):]
t=t.replace("Mid","Wide").replace("yolo_mid","yolo_wide").replace("d.d[1] == 64 && d.d[2] == 80 && d.d[3] == 80","d.d[1] == 128 && d.d[2] == 40 && d.d[3] == 40").replace('36928','147584')
t=t.replace('mid<false, 16, 16, 32, 32>', 'wide<false>').replace('mid<true, 16, 8, 32, 32>', 'wide<true>').replace('dim3(5, 10), 256','dim3(5, 5), 512')
(p/'wide.cu').write_text(s+'\n'+t)
