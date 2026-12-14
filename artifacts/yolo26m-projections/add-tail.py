from pathlib import Path
d=Path('tools/engine_plugins/projections')
p=d/'gemm.cuh'
s=p.read_text().replace('x += r0 * 16 + 8;', 'x += r0 * (2*I/8) + I/8;').replace('input<BM, K, nt, 128>(a, x, step);','input<BM, K, nt, 2*I>(a, x, step);')
s=s.replace('static_assert(I == 64 && O == 64 && !Split);','static_assert(I == O && (O == 64 || O == 128) && !Split);')
s=s.replace('uint4 *dest = (c0 + wn + 32 * n == 0) ? y : second;', '''const int start=c0+wn+32*n;
                uint4 *dest = (start < O/2) ? y : second;''')
s=s.replace('dest[row * 4 + lane % 4]', 'dest[row * (O/16) + start%(O/2)/8 + lane%4]')
s=s.replace('    static_assert(I == 64 ||', '    constexpr int sites = (I >= 384 || (I==128 && (Dual || Split))) ? 6400 : 25600;\n    static_assert(I == 64 ||').replace('(I >= 384 ? 6400 : 25600) / BM','sites / BM')
p.write_text(s)
p=d/'plugins.cu'
s=p.read_text().replace('#include <cstring>', '#include <cstring>\n#include <array>')
s=s.replace('constexpr Shape specs[] = {','''template<bool Dual> constexpr auto shapes() {
    if constexpr (Dual) return std::array<Shape,2>{{
       {128,160,0,64*64+64,32,160},
       {256,80,0,128*128+128,64,80}
    }};
    else return std::array<Shape,9>{{
    {256,80,128,384*256+256,256,80}, // model.16/cv2
    {64,80,64,128*128+128,128,80}, // model.16/m.0/cv3''')
s=s.replace('};\nconstexpr Shape dualSpec{128, 160, 0, 64 * 64 + 64, 32, 160};','''}};
}''')
i=s.index('        if constexpr (Dual) {')
j=s.index('        return {};\n    }\n    bool supports')
s=s[:i]+'''        for (const auto &v : shapes<Dual>()) {
            if (in[0].d[1]->getConstantValue()!=v.first || in[0].d[2]->getConstantValue()!=v.side ||
                in[0].d[3]->getConstantValue()!=v.side || in[1].d[0]->getConstantValue()!=v.weights ||
                count!=(v.second?3:2)) continue;
            auto d=in[0];
            d.d[1]=b.constant(v.out);
            d.d[2]=d.d[3]=b.constant(v.outSide);
            return d;
        }
'''+s[j:]
i=s.index('        if constexpr (Dual)\n')
j=s.index('        return false;\n    }\n    void configure')
s=s[:i]+'''        for (const auto &v : shapes<Dual>()) {
            if (ins!=(v.second?3:2) || !feature(d[0],v.first,v.side)) continue;
            if (pos>=1 && !packed(d[1],v.weights)) continue;
            if (ins==3 && pos>=2 && !feature(d[2],v.second,v.outSide)) continue;
            if (pos<ins || feature(d[pos],v.out,v.outSide)) return true;
        }
'''+s[j:]
i=s.index('        if constexpr (Dual) {')
j=s.index('                if (v.first == 512)')
s=s[:i]+'''        for (const auto &v : shapes<Dual>()) {
            if (inputs_!=(v.second?3:2) || !feature(in[0],v.first,v.side) ||
                !packed(in[1],v.weights) || (v.second && !feature(in[2],v.second,v.outSide)) ||
                !feature(out[0],v.out,v.outSide)) continue;
            const auto x=input[0],w=input[1];
            auto y=output[0];
            if constexpr (Dual) {
                if(!feature(out[1],v.out,v.outSide)) return 1;
                if(v.first==256)
                    return projection::invoke<128,128,64,128,32,32,32,3,0,true>(x,w,y,stream,nullptr,output[1]);
                return projection::invoke<64,64,128,64,32,32,32,2,0,true>(x,w,y,stream,nullptr,output[1]);
            } else {
                if(v.first==256) return projection::invoke<384,256,64,256,32,64,32,2,256>(x,w,y,stream,input[2]);
                if(v.first==64 && v.second==64) return projection::invoke<128,128,64,128,32,32,32,3,64>(x,w,y,stream,input[2]);
'''+s[j:]
s=s.replace('            }\n        return 1;\n    }\n    explicit','            }\n        }\n        return 1;\n    }\n    explicit')
p.write_text(s)
