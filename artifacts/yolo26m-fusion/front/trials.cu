#include "kernel.cuh"
extern "C" int run(int mode, const uint4 *x, const uint4 *w, const uint4 *w2, uint4 *y, uint4 *a, uint4 *b,
                   cudaStream_t stream) {
#define V(ID, ...)                                                                                           \
    case ID:                                                                                                 \
        return front::launch<__VA_ARGS__>(x, w, w2, y, a, b, stream)
    switch (mode) {
    case -1: {
        int e = projection::invoke<128, 128, 64, 128, 32, 32, 32, 3>(x, w, y, stream);
        return e ? e
                 : projection::invoke<64, 64, 128, 64, 32, 32, 32, 2, 0, true>(y, w2, a, stream, nullptr, b);
    }
        V(0, 64, 32, 32, 3, 32, 32);
        V(1, 64, 32, 32, 2, 32, 32);
        V(2, 64, 32, 64, 3, 32, 32);
        V(3, 64, 32, 64, 2, 32, 32);
        V(4, 128, 32, 64, 2, 32, 32);
        V(5, 128, 32, 64, 3, 32, 32);
        V(6, 128, 64, 32, 2, 32, 32);
        V(7, 128, 64, 32, 3, 32, 32);
        V(8, 64, 16, 64, 3, 32, 32);
        V(9, 64, 16, 64, 2, 32, 32);
        V(10, 64, 32, 32, 2, 32, 64);
        V(11, 64, 32, 64, 2, 32, 64);
        V(12, 128, 32, 64, 2, 32, 64);
        V(13, 128, 64, 32, 2, 32, 64);
        V(14, 32, 16, 64, 3, 32, 32);
        V(15, 32, 16, 64, 2, 32, 32);
        V(16, 32, 32, 32, 3, 32, 32);
        V(17, 32, 32, 32, 2, 32, 32);
    default:
        return -1;
    }
}
