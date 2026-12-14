#include "gemm.cuh"
namespace projection {
template <int I, int O> int run(const void *x, const void *w, void *y, cudaStream_t st, int mode) {
#define VARIANT(ID, ...)                                                                                     \
    case ID:                                                                                                 \
        return invoke<I, O, __VA_ARGS__>(x, w, y, st)
    switch (mode) {
        VARIANT(0, 128, 128, 64, 64, 32, 3);
        VARIANT(1, 128, 128, 64, 32, 32, 3);
        VARIANT(2, 128, 128, 32, 64, 32, 3);
        VARIANT(3, 128, 256, 64, 64, 32, 3);
        VARIANT(4, 128, 256, 64, 64, 32, 2);
        VARIANT(5, 64, 128, 32, 64, 32, 3);
        VARIANT(6, 128, 64, 64, 32, 32, 3);
        VARIANT(7, 64, 256, 32, 64, 32, 2);
        VARIANT(8, 64, 128, 32, 64, 64, 3);
        VARIANT(9, 128, 128, 64, 64, 64, 3);
        VARIANT(10, 128, 128, 64, 32, 64, 3);
        VARIANT(11, 128, 128, 32, 64, 64, 3);
    }
    return -1;
#undef VARIANT
}
} // namespace projection
extern "C" int run_k13(const void *x, const void *w, void *y, cudaStream_t st, int mode) {
    return projection::run<192, 256>(x, w, y, st, mode);
}
extern "C" int run_k25(const void *x, const void *w, void *y, cudaStream_t st, int mode) {
    return projection::run<384, 512>(x, w, y, st, mode);
}
