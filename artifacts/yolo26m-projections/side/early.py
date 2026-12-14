from pathlib import Path as P
s=P('direct.cu').read_text()
s=s.replace('        for (int r = 0; r < 4; ++r) add[r] = skip[base + r * 640];','''        for (int r = 0; r < 4; ++r) {
            auto& v = add[r];
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                : "l"(skip + base + r * 640) : "memory");
        }''')
s=s.replace('    unsigned acc[2][4][2] = {};','''    unsigned shifts[4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const auto* bias = reinterpret_cast<const unsigned*>(weights + 1152);
        asm volatile("ld.global.ca.u32 %0, [%1];"
            : "=r"(shifts[n]) : "l"(bias + 4 * n + col) : "memory");
    }
    unsigned acc[2][4][2] = {};''')
s=s.replace('    const auto* bias = reinterpret_cast<const half2*>(weights + 1152);\n','').replace('const half2 shift = bias[4 * n + col];','const half2 shift = pairValue(shifts[n]);')
s=s.replace('    asm volatile("cp.async.wait_group 0;" ::: "memory");\n','').replace('    __syncthreads();','    asm volatile("cp.async.wait_group 0;" ::: "memory");\n    __syncthreads();',1)
P('early.cu').write_text(s)
s=P('direct.cu').read_text().replace('__global__ void narrow','__global__ __launch_bounds__(128, 7) void narrow')
P('bounded.cu').write_text(s)
