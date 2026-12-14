from pathlib import Path
p=Path('projection.cu')
s=Path('base.cu').read_text()
s=s[:s.index('template<int I,int O>\nint run')]+'}\n'
s=s.replace('int K,int S>', 'int K,int S,int Split=0>')
s=s.replace('uint4* y) {','uint4* y, const uint4* other) {')
s=s.replace('cudaStream_t st) {','cudaStream_t st,const void* other=nullptr) {')
s=s.replace('WN,K,S>', 'WN,K,S,Split>')
s=s.replace('(uint4*)y);','(uint4*)y,(const uint4*)other);')
s=s.replace('x+=r0*(I/8);', '''x+=r0*((Split ? Split : I)/8);
    if constexpr(Split)other+=r0*((I-Split)/8);
    auto copyA=[&](U a,int step){
        if constexpr(Split){
            if(step*K<Split)input<BM,K,nt,Split>(a,x,step);
            else input<BM,K,nt,I-Split>(a,other,step-Split/K);
        } else input<BM,K,nt,I>(a,x,step);
    };
    ''').replace('input<BM,K,nt,I>(sm+s*bytes,x,s);','copyA(sm+s*bytes,s);').replace('input<BM,K,nt,I>(dst,x,s+look);','copyA(dst,s+look);')
p.write_text(s)
