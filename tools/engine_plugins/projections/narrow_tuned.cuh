// The row starts with one halo pixel. XOR groups of eight 16-byte
// slices by pairs of pixels so every 8-pixel window hits all eight slices.
__device__ __forceinline__ int slotOf(int x, int c) { return x * 4 + (c ^ ((x >> 1) & 3)); }

__device__ __forceinline__ void copy16(uint4 *dst, const uint4 *src, bool valid) {
    const unsigned address = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}

template <bool Residual>
__global__ __launch_bounds__(128, Residual ? 6 : 7) void narrow(const uint4 *__restrict__ x,
                                                                const uint4 *__restrict__ weights,
                                                                const uint4 *skip, uint4 *y) {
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
    uint4 *stage = tile + warp * 128;
    uint4 add[4];
    if constexpr (Residual) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
            add[r] = skip[base + r * 640];
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    unsigned acc[2][4][2] = {};
    __syncthreads();
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        uint4 b[4];
#pragma unroll
        for (int n = 0; n < 4; ++n)
            b[n] = weights[(tap * 4 + n) * 32 + lane];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int p = (wy + m * 2 + tap / 3 + (lane / 8) % 2) * 72 +
                              slotOf(wx + lane % 8 + tap % 3, k * 2 + lane / 16);
                const auto address = unsigned(__cvta_generic_to_shared(tile + p));
                unsigned a[4];
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                    : "r"(address)
                    : "memory");
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                        : "+r"(acc[m][n][0]), "+r"(acc[m][n][1])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(k ? b[n].z : b[n].x),
                          "r"(k ? b[n].w : b[n].y));
                }
            }
        }
    }
    __syncthreads();
    if constexpr (Residual) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
            stage[r * 32 + slotOf(lane / 4, col)] = add[r];
        __syncwarp();
    }
    const auto *bias = reinterpret_cast<const half2 *>(weights + 1152);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const half2 shift = bias[4 * n + col];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const half2 v = pairValue(acc[r / 2][n][r % 2]);
            auto &slot = reinterpret_cast<half2 *>(stage + r * 32 + slotOf(lane / 4, n))[col];
            const half2 extra = Residual ? slot : __float2half2_rn(0.0f);
            slot = __halves2half2(activate<Residual>(v.x, shift.x, extra.x),
                                  activate<Residual>(v.y, shift.y, extra.y));
        }
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 4; ++r)
        y[base + r * 640] = stage[r * 32 + slotOf(lane / 4, col)];
}
