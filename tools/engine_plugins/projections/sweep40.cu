// Two FP16 HWC8 inputs, 40x40 spatial positions, 768 total channels.
// Coefficients are 512 interleaved 768-element filters followed by 512 biases.
#include "gemm.cuh"

namespace {
template <int Split>
int dispatch(int mode, const void *a, const void *b, const void *w, void *y, cudaStream_t stream) {
#ifdef PADDED_SPLIT
    // This search also tries 128- and 256-row blocks. Mode 0 is the
    // previous winner (original mode 16), not the original mode 0.
#define ENTRY(id, bm, bn, wm, wn, k, stages) \
    case id: return projection::invoke<768, 512, bm, bn, wm, wn, k, stages, Split>(a, w, y, stream, b)
    switch (mode) {
        ENTRY(0, 64, 256, 64, 32, 32, 2);
        ENTRY(1, 128, 256, 32, 64, 32, 2);
        ENTRY(2, 128, 256, 32, 64, 32, 3);
        ENTRY(3, 128, 256, 32, 64, 32, 4);
        ENTRY(4, 128, 256, 64, 32, 32, 2);
        ENTRY(5, 128, 256, 64, 32, 32, 3);
        ENTRY(6, 128, 256, 64, 32, 32, 4);
        ENTRY(7, 128, 256, 64, 64, 32, 2);
        ENTRY(8, 128, 256, 64, 64, 32, 3);
        ENTRY(9, 128, 256, 64, 64, 32, 4);
        ENTRY(10, 128, 256, 64, 128, 32, 2);
        ENTRY(11, 128, 256, 64, 128, 32, 3);
        ENTRY(12, 128, 256, 64, 128, 32, 4);
        ENTRY(13, 128, 256, 128, 64, 32, 2);
        ENTRY(14, 128, 256, 128, 64, 32, 3);
        ENTRY(15, 128, 256, 128, 64, 32, 4);
        ENTRY(16, 128, 256, 32, 128, 32, 2);
        ENTRY(17, 128, 256, 32, 128, 32, 3);
        ENTRY(18, 128, 256, 32, 128, 32, 4);
        ENTRY(19, 128, 256, 128, 32, 32, 2);
        ENTRY(20, 128, 256, 128, 32, 32, 3);
        ENTRY(21, 128, 256, 128, 32, 32, 4);
        ENTRY(22, 64, 512, 64, 64, 32, 2);
        ENTRY(23, 64, 512, 64, 128, 32, 2);
        ENTRY(24, 64, 512, 32, 128, 32, 2);
        ENTRY(25, 128, 128, 32, 64, 32, 2);
        ENTRY(26, 128, 128, 32, 64, 32, 3);
        ENTRY(27, 128, 128, 32, 64, 32, 4);
        ENTRY(28, 128, 128, 64, 32, 32, 2);
        ENTRY(29, 128, 128, 64, 32, 32, 3);
        ENTRY(30, 128, 128, 64, 32, 32, 4);
        ENTRY(31, 128, 128, 64, 64, 32, 2);
        ENTRY(32, 128, 128, 64, 64, 32, 3);
        ENTRY(33, 128, 128, 64, 64, 32, 4);
        ENTRY(34, 128, 128, 32, 128, 32, 2);
        ENTRY(35, 128, 128, 32, 128, 32, 3);
        ENTRY(36, 128, 128, 32, 128, 32, 4);
        ENTRY(37, 128, 128, 128, 32, 32, 2);
        ENTRY(38, 128, 128, 128, 32, 32, 3);
        ENTRY(39, 128, 128, 128, 32, 32, 4);
        ENTRY(40, 256, 128, 32, 64, 32, 2);
        ENTRY(41, 256, 128, 32, 64, 32, 3);
        ENTRY(42, 256, 128, 32, 64, 32, 4);
        ENTRY(43, 256, 128, 64, 32, 32, 2);
        ENTRY(44, 256, 128, 64, 32, 32, 3);
        ENTRY(45, 256, 128, 64, 32, 32, 4);
        ENTRY(46, 256, 128, 64, 64, 32, 2);
        ENTRY(47, 256, 128, 64, 64, 32, 3);
        ENTRY(48, 256, 128, 64, 64, 32, 4);
        ENTRY(49, 256, 128, 64, 128, 32, 2);
        ENTRY(50, 256, 128, 64, 128, 32, 3);
        ENTRY(51, 256, 128, 64, 128, 32, 4);
        ENTRY(52, 256, 128, 128, 64, 32, 2);
        ENTRY(53, 256, 128, 128, 64, 32, 3);
        ENTRY(54, 256, 128, 128, 64, 32, 4);
        ENTRY(55, 256, 128, 32, 128, 32, 2);
        ENTRY(56, 256, 128, 32, 128, 32, 3);
        ENTRY(57, 256, 128, 32, 128, 32, 4);
        ENTRY(58, 256, 128, 128, 32, 32, 2);
        ENTRY(59, 256, 128, 128, 32, 32, 3);
        ENTRY(60, 256, 128, 128, 32, 32, 4);
        ENTRY(61, 128, 512, 64, 64, 32, 2);
        ENTRY(62, 128, 512, 64, 128, 32, 2);
        ENTRY(63, 128, 512, 128, 64, 32, 2);
        ENTRY(64, 128, 512, 32, 128, 32, 2);
        ENTRY(65, 128, 512, 128, 32, 32, 2);
        ENTRY(66, 256, 256, 64, 64, 32, 2);
        ENTRY(67, 256, 256, 64, 64, 32, 3);
        ENTRY(68, 256, 256, 64, 128, 32, 2);
        ENTRY(69, 256, 256, 64, 128, 32, 3);
        ENTRY(70, 256, 256, 128, 64, 32, 2);
        ENTRY(71, 256, 256, 128, 64, 32, 3);
        ENTRY(72, 256, 256, 32, 128, 32, 2);
        ENTRY(73, 256, 256, 32, 128, 32, 3);
        ENTRY(74, 256, 256, 128, 32, 32, 2);
        ENTRY(75, 256, 256, 128, 32, 32, 3);
        ENTRY(76, 64, 256, 32, 64, 32, 2);
        ENTRY(77, 64, 256, 32, 64, 32, 3);
        ENTRY(78, 64, 256, 32, 64, 32, 4);
        ENTRY(79, 64, 256, 64, 32, 32, 3);
        ENTRY(80, 64, 256, 64, 32, 32, 4);
        ENTRY(81, 64, 256, 64, 64, 32, 2);
        ENTRY(82, 64, 256, 64, 64, 32, 3);
        ENTRY(83, 64, 256, 64, 64, 32, 4);
        ENTRY(84, 64, 256, 32, 128, 32, 2);
        ENTRY(85, 64, 256, 32, 128, 32, 3);
        ENTRY(86, 64, 256, 32, 128, 32, 4);
    }
#else
    // Every CTA covers 64 spatial positions. Retain the original mode numbers
    // so timing files can be compared across builds.
#define ENTRY(id, bn, wm, wn, k, stages) \
    case id: return projection::invoke<768, 512, 64, bn, wm, wn, k, stages, Split>(a, w, y, stream, b)
    switch (mode) {
        ENTRY(0, 128, 32, 64, 32, 3);
        ENTRY(1, 128, 32, 64, 32, 2);
        ENTRY(2, 128, 32, 64, 32, 4);
        ENTRY(3, 128, 64, 32, 32, 3);
        ENTRY(4, 128, 64, 64, 32, 3);
        ENTRY(5, 256, 32, 64, 32, 2);
        ENTRY(6, 256, 32, 64, 32, 3);
        ENTRY(7, 256, 64, 64, 32, 3);
        ENTRY(8, 128, 32, 32, 32, 3);
        ENTRY(9, 128, 32, 64, 64, 2);
        ENTRY(10, 128, 32, 64, 64, 3);
        ENTRY(11, 128, 64, 32, 64, 2);
        ENTRY(12, 128, 64, 64, 64, 2);
        ENTRY(13, 256, 64, 64, 64, 2);
        ENTRY(14, 128, 64, 32, 32, 4);
        ENTRY(15, 128, 64, 64, 32, 4);
        ENTRY(16, 256, 64, 32, 32, 2);
        ENTRY(17, 256, 64, 32, 32, 3);
    }
#endif
#undef ENTRY
    return cudaErrorInvalidValue;
}
} // namespace

extern "C" int run(int split, int mode, const void *a, const void *b, const void *w, void *y,
                   cudaStream_t stream) {
#ifdef PADDED_SPLIT
    static_assert(PADDED_SPLIT == 256 || PADDED_SPLIT == 512);
    if (split != PADDED_SPLIT)
        return cudaErrorInvalidValue;
    return dispatch<PADDED_SPLIT>(mode, a, b, w, y, stream);
#else
    switch (split) {
    case 512: return dispatch<512>(mode, a, b, w, y, stream);
    case 256: return dispatch<256>(mode, a, b, w, y, stream);
    default: return cudaErrorInvalidValue;
    }
#endif
}

#ifdef PADDED_SPLIT
// Let the runner reject mismatches even for modes shared by the two sweeps.
extern "C" int padded_split() { return PADDED_SPLIT; }
#endif
