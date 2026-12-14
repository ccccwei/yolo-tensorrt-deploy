from pathlib import Path as P
s = P('../../../tools/engine_plugins/narrow.cu').read_text()
a=s.index('// Each row')
b=s.index('    #pragma unroll\n    for (int tap',a)
c=s.index('                const int p =',b)
d=s.index('                unsigned a[4];',c)
e=s.index('    // Reuse the input',d)
f=s.index('    const auto* bias =',e)
for mode in ['prefetch','direct']:
 t=s[:a]+'''// The row starts with one halo pixel. XOR groups of eight 16-byte
// slices by pairs of pixels so every 8-pixel window hits all eight slices.
__device__ __forceinline__ int slotOf(int x, int c) {
    return x * 4 + (c ^ ((x >> 1) & 3));
}

__device__ __forceinline__ void copy16(uint4* dst, const uint4* src, bool valid) {
    const unsigned address = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(address), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template<bool Residual>
__global__ void narrow(const uint4* __restrict__ x, const uint4* __restrict__ weights,
                       const uint4* skip, uint4* y) {
    // Assign 16 contiguous columns and two rows to a block on every
    // iteration. Only the final 80 halo vectors use a different layout.
    __shared__ uint4 tile[18 * 10 * 4];
    const int tx = threadIdx.x, warp = tx / 32, lane = tx % 32;
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 8;
    const int wx = (warp % 2) * 8, wy = (warp / 2) * 4;
    const int col = lane % 4;
    const int base = ((y0 + wy) * 160 + x0 + wx + lane / 4) * 4 + col;
    const int inside = (tx % 64) / 4;
    const int offset = slotOf(inside + 1, col);
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int sy = tx / 64 + 2 * j;
        const int iy = y0 + sy - 1;
        const bool valid = unsigned(iy) < 160;
        const int src = valid ? (iy * 160 + x0 + inside) * 4 + col : 0;
        copy16(tile + sy * 72 + offset, x + src, valid);
    }
    if (tx < 80) {
        const int sx = ((tx / 4) % 2) * 17;
        const int sy = tx / 8;
        const int ix = x0 + sx - 1, iy = y0 + sy - 1;
        const bool valid = unsigned(ix) < 160 && unsigned(iy) < 160;
        const int src = valid ? (iy * 160 + ix) * 4 + col : 0;
        copy16(tile + sy * 72 + slotOf(sx, col), x + src, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
'''
 if mode=='prefetch':
  t+='''    // The second asynchronous group prefetches the residual. Each warp
    // touches only its own 32-pixel segment, reused for output after MMA.
    __shared__ uint4 residual[Residual ? 512 : 1];
    uint4* stage = (Residual ? residual : tile) + warp * 128;
    if constexpr (Residual) {
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            copy16(stage + r*32 + slotOf(lane/4, col), skip + base + r * 640, true);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
'''
 else:
  t+='''    uint4* stage = tile + warp * 128;
    uint4 add[4];
    if constexpr (Residual) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) add[r] = skip[base + r * 640];
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
'''
 t+='''    unsigned acc[2][4][2] = {};
    __syncthreads();
'''+s[b:c]+'''                const int p = (wy + m * 2 + tap / 3 + (lane / 8) % 2) * 72
                            + slotOf(wx + lane % 8 + tap % 3, k*2 + lane/16);
                const auto address = unsigned(__cvta_generic_to_shared(tile + p));
'''+s[d:e]
 if mode=='prefetch':
  t+='''    if constexpr (Residual) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
    } else {
        __syncthreads();
    }
'''
 else:
  t+='''    __syncthreads();
    if constexpr (Residual) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) stage[r*32 + slotOf(lane/4, col)] = add[r];
        __syncwarp();
    }
'''
 t+=s[f:].replace('reinterpret_cast<half2*>(stage)[(r*8 + lane/4)*20 + 4*n + col]','reinterpret_cast<half2*>(stage + r*32 + slotOf(lane/4, n))[col]').replace('stage[(r*8 + lane/4)*5 + col]','stage[r*32 + slotOf(lane/4, col)]')
 P(mode+'.cu').write_text(t)
