from pathlib import Path
s=Path('narrow-v0.cu').read_text()
s=s[:s.index('class Narrow final')]+'}\n'
s=s.replace('half silu(half v)', 'half silu(half v, half skip)').replace('return __float2half_rn(x * fmaf(0.5f, t, 0.5f));','return __float2half_rn(fmaf(x, fmaf(0.5f, t, 0.5f), __half2float(skip)));')
s=s.replace('uint4 add[4];','half2 add[4][4];').replace('for (int row = 0; row < 4; ++row) add[row] = skip[base + row * 640];','''for (int row = 0; row < 4; ++row)
            for (int n = 0; n < 4; ++n) add[row][n] = reinterpret_cast<const half2*>(skip)[(base-col + row * 640 + n)*4+col];''')
s=s.replace('silu(v.x), silu(v.y)','silu(v.x, add[r][n].x), silu(v.y, add[r][n].y)')
s=s[:s.index('        if constexpr (Residual) {\n            v.x')] + s[s.index('        y[base + r*640]'):]
Path('micro-body.cuh').write_text(s)
