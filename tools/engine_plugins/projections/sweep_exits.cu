// FP16 HWC8 split-input 1x1 projections at model.2/cv2 and model.4/cv2.
// Build each width separately to keep compilation time and peak memory bounded.
#include "gemm.cuh"

#ifndef EXIT_SPLIT
#error "Set -DEXIT_SPLIT=128 (160x160) or -DEXIT_SPLIT=256 (80x80)"
#endif

namespace {
constexpr int splitChannels = EXIT_SPLIT;
static_assert(splitChannels == 128 || splitChannels == 256);
constexpr int inputChannels = splitChannels + splitChannels / 2;
constexpr int outputChannels = splitChannels * 2;
} // namespace

extern "C" int run(int split, int mode, const void *left, const void *right, const void *weights,
                   void *out, cudaStream_t stream) {
    // A width mismatch would let the kernel address buffers of the wrong size.
    if (split != splitChannels)
        return cudaErrorInvalidValue;

// Preserve original mode IDs, including configurations that can exceed register
// limits. The host checks cudaErrorLaunchOutOfResources on the first launch.
// The two-mode build instantiates only the reference (0) and candidate (24).
#define ENTRY(id, bm, bn, wm, wn, k, stages)                                                \
    case id:                                                                                \
        return projection::invoke<inputChannels, outputChannels, bm, bn, wm, wn, k, stages, \
                                  splitChannels>(left, weights, out, stream, right)

    switch (mode) {
        ENTRY(0, 64, 256, 32, 64, 32, 2);
#ifndef EXIT_SMOKE
        ENTRY(1, 64, 256, 32, 64, 32, 3);
        ENTRY(2, 64, 256, 32, 64, 32, 4);
        ENTRY(3, 64, 256, 64, 32, 32, 2);
        ENTRY(4, 64, 256, 64, 32, 32, 3);
        ENTRY(5, 64, 256, 64, 32, 32, 4);
        ENTRY(6, 64, 256, 64, 64, 32, 2);
        ENTRY(7, 64, 256, 64, 64, 32, 3);
        ENTRY(8, 64, 256, 64, 64, 32, 4);
        ENTRY(9, 64, 256, 32, 128, 32, 2);
        ENTRY(10, 64, 256, 32, 128, 32, 3);
        ENTRY(11, 64, 256, 32, 128, 32, 4);
        ENTRY(12, 128, 256, 32, 64, 32, 2);
        ENTRY(13, 128, 256, 32, 64, 32, 3);
        ENTRY(14, 128, 256, 32, 64, 32, 4);
        ENTRY(15, 128, 256, 64, 32, 32, 2);
        ENTRY(16, 128, 256, 64, 32, 32, 3);
        ENTRY(17, 128, 256, 64, 32, 32, 4);
        ENTRY(18, 128, 256, 64, 64, 32, 2);
        ENTRY(19, 128, 256, 64, 64, 32, 3);
        ENTRY(20, 128, 256, 64, 64, 32, 4);
        ENTRY(21, 128, 256, 32, 128, 32, 2);
        ENTRY(22, 128, 256, 32, 128, 32, 3);
        ENTRY(23, 128, 256, 32, 128, 32, 4);
#endif
        ENTRY(24, 128, 256, 64, 128, 32, 2);
#ifndef EXIT_SMOKE
        ENTRY(25, 128, 256, 64, 128, 32, 3);
        ENTRY(26, 128, 256, 64, 128, 32, 4);
        ENTRY(27, 128, 256, 128, 32, 32, 2);
        ENTRY(28, 128, 256, 128, 32, 32, 3);
        ENTRY(29, 128, 256, 128, 32, 32, 4);
        ENTRY(30, 128, 128, 32, 64, 32, 2);
        ENTRY(31, 128, 128, 32, 64, 32, 3);
        ENTRY(32, 128, 128, 32, 64, 32, 4);
        ENTRY(33, 128, 128, 64, 32, 32, 2);
        ENTRY(34, 128, 128, 64, 32, 32, 3);
        ENTRY(35, 128, 128, 64, 32, 32, 4);
        ENTRY(36, 128, 128, 64, 64, 32, 2);
        ENTRY(37, 128, 128, 64, 64, 32, 3);
        ENTRY(38, 128, 128, 64, 64, 32, 4);
        ENTRY(39, 128, 128, 32, 32, 32, 2);
        ENTRY(40, 128, 128, 32, 32, 32, 3);
        ENTRY(41, 128, 128, 32, 32, 32, 4);
        ENTRY(42, 128, 128, 16, 64, 32, 2);
        ENTRY(43, 128, 128, 16, 64, 32, 3);
        ENTRY(44, 128, 128, 16, 64, 32, 4);
        ENTRY(45, 128, 128, 32, 128, 32, 2);
        ENTRY(46, 128, 128, 32, 128, 32, 3);
        ENTRY(47, 128, 128, 32, 128, 32, 4);
        ENTRY(48, 128, 128, 128, 32, 32, 2);
        ENTRY(49, 128, 128, 128, 32, 32, 3);
        ENTRY(50, 128, 128, 128, 32, 32, 4);
        ENTRY(51, 64, 128, 32, 64, 32, 2);
        ENTRY(52, 64, 128, 32, 64, 32, 3);
        ENTRY(53, 64, 128, 32, 64, 32, 4);
        ENTRY(54, 64, 128, 64, 32, 32, 2);
        ENTRY(55, 64, 128, 64, 32, 32, 3);
        ENTRY(56, 64, 128, 64, 32, 32, 4);
        ENTRY(57, 64, 128, 32, 32, 32, 2);
        ENTRY(58, 64, 128, 32, 32, 32, 3);
        ENTRY(59, 64, 128, 32, 32, 32, 4);
        ENTRY(60, 64, 128, 16, 64, 32, 2);
        ENTRY(61, 64, 128, 16, 64, 32, 3);
        ENTRY(62, 64, 128, 16, 64, 32, 4);
        ENTRY(63, 256, 128, 32, 64, 32, 2);
        ENTRY(64, 256, 128, 32, 64, 32, 3);
        ENTRY(65, 256, 128, 32, 64, 32, 4);
        ENTRY(66, 256, 128, 64, 32, 32, 2);
        ENTRY(67, 256, 128, 64, 32, 32, 3);
        ENTRY(68, 256, 128, 64, 32, 32, 4);
        ENTRY(69, 256, 128, 64, 64, 32, 2);
        ENTRY(70, 256, 128, 64, 64, 32, 3);
        ENTRY(71, 256, 128, 64, 64, 32, 4);
        ENTRY(72, 256, 128, 32, 128, 32, 2);
        ENTRY(73, 256, 128, 32, 128, 32, 3);
        ENTRY(74, 256, 128, 32, 128, 32, 4);
        ENTRY(75, 256, 128, 64, 128, 32, 2);
        ENTRY(76, 256, 128, 64, 128, 32, 3);
        ENTRY(77, 256, 128, 64, 128, 32, 4);
        ENTRY(78, 256, 128, 128, 32, 32, 2);
        ENTRY(79, 256, 128, 128, 32, 32, 3);
        ENTRY(80, 256, 128, 128, 32, 32, 4);
        ENTRY(81, 128, 64, 32, 64, 32, 2);
        ENTRY(82, 128, 64, 32, 64, 32, 3);
        ENTRY(83, 128, 64, 32, 64, 32, 4);
        ENTRY(84, 128, 64, 64, 32, 32, 2);
        ENTRY(85, 128, 64, 64, 32, 32, 3);
        ENTRY(86, 128, 64, 64, 32, 32, 4);
        ENTRY(87, 128, 64, 32, 32, 32, 2);
        ENTRY(88, 128, 64, 32, 32, 32, 3);
        ENTRY(89, 128, 64, 32, 32, 32, 4);
        ENTRY(90, 128, 64, 16, 64, 32, 2);
        ENTRY(91, 128, 64, 16, 64, 32, 3);
        ENTRY(92, 128, 64, 16, 64, 32, 4);
        ENTRY(93, 32, 256, 32, 64, 32, 2);
        ENTRY(94, 32, 256, 32, 64, 32, 3);
        ENTRY(95, 32, 256, 32, 64, 32, 4);
        ENTRY(96, 256, 64, 32, 64, 32, 2);
        ENTRY(97, 256, 64, 32, 64, 32, 3);
        ENTRY(98, 256, 64, 32, 64, 32, 4);
        ENTRY(99, 256, 64, 64, 32, 32, 2);
        ENTRY(100, 256, 64, 64, 32, 32, 3);
        ENTRY(101, 256, 64, 64, 32, 32, 4);
        ENTRY(102, 256, 64, 64, 64, 32, 2);
        ENTRY(103, 256, 64, 64, 64, 32, 3);
        ENTRY(104, 256, 64, 64, 64, 32, 4);
        ENTRY(105, 256, 64, 128, 32, 32, 2);
        ENTRY(106, 256, 64, 128, 32, 32, 3);
        ENTRY(107, 256, 64, 128, 32, 32, 4);
        ENTRY(108, 64, 256, 32, 64, 64, 2);
        ENTRY(109, 64, 256, 64, 32, 64, 2);
        ENTRY(110, 64, 256, 64, 64, 64, 2);
        ENTRY(111, 64, 256, 32, 32, 64, 2);
        ENTRY(112, 64, 256, 16, 64, 64, 2);
        ENTRY(113, 64, 256, 32, 128, 64, 2);
        ENTRY(114, 128, 256, 32, 64, 64, 2);
        ENTRY(115, 128, 256, 64, 32, 64, 2);
        ENTRY(116, 128, 256, 64, 64, 64, 2);
        ENTRY(117, 128, 256, 32, 128, 64, 2);
        ENTRY(118, 128, 256, 64, 128, 64, 2);
        ENTRY(119, 128, 256, 128, 32, 64, 2);
        ENTRY(120, 128, 128, 32, 64, 64, 2);
        ENTRY(121, 128, 128, 32, 64, 64, 3);
        ENTRY(122, 128, 128, 64, 32, 64, 2);
        ENTRY(123, 128, 128, 64, 32, 64, 3);
        ENTRY(124, 128, 128, 64, 64, 64, 2);
        ENTRY(125, 128, 128, 64, 64, 64, 3);
        ENTRY(126, 128, 128, 32, 32, 64, 2);
        ENTRY(127, 128, 128, 32, 32, 64, 3);
        ENTRY(128, 128, 128, 16, 64, 64, 2);
        ENTRY(129, 128, 128, 16, 64, 64, 3);
        ENTRY(130, 128, 128, 32, 128, 64, 2);
        ENTRY(131, 128, 128, 32, 128, 64, 3);
        ENTRY(132, 128, 128, 128, 32, 64, 2);
        ENTRY(133, 128, 128, 128, 32, 64, 3);
        ENTRY(134, 64, 128, 32, 64, 64, 2);
        ENTRY(135, 64, 128, 32, 64, 64, 3);
        ENTRY(136, 64, 128, 64, 32, 64, 2);
        ENTRY(137, 64, 128, 64, 32, 64, 3);
        ENTRY(138, 64, 128, 32, 32, 64, 2);
        ENTRY(139, 64, 128, 32, 32, 64, 3);
        ENTRY(140, 64, 128, 16, 64, 64, 2);
        ENTRY(141, 64, 128, 16, 64, 64, 3);
        ENTRY(142, 256, 128, 32, 64, 64, 2);
        ENTRY(143, 256, 128, 64, 32, 64, 2);
        ENTRY(144, 256, 128, 64, 64, 64, 2);
        ENTRY(145, 256, 128, 32, 128, 64, 2);
        ENTRY(146, 256, 128, 64, 128, 64, 2);
        ENTRY(147, 256, 128, 128, 32, 64, 2);
        ENTRY(148, 128, 64, 32, 64, 64, 2);
        ENTRY(149, 128, 64, 32, 64, 64, 3);
        ENTRY(150, 128, 64, 64, 32, 64, 2);
        ENTRY(151, 128, 64, 64, 32, 64, 3);
        ENTRY(152, 128, 64, 32, 32, 64, 2);
        ENTRY(153, 128, 64, 32, 32, 64, 3);
        ENTRY(154, 128, 64, 16, 64, 64, 2);
        ENTRY(155, 128, 64, 16, 64, 64, 3);
        ENTRY(156, 32, 256, 32, 64, 64, 2);
        ENTRY(157, 32, 256, 32, 32, 64, 2);
        ENTRY(158, 32, 256, 16, 64, 64, 2);
        ENTRY(159, 256, 64, 32, 64, 64, 2);
        ENTRY(160, 256, 64, 64, 32, 64, 2);
        ENTRY(161, 256, 64, 64, 64, 64, 2);
        ENTRY(162, 256, 64, 32, 32, 64, 2);
        ENTRY(163, 256, 64, 16, 64, 64, 2);
        ENTRY(164, 256, 64, 128, 32, 64, 2);
#endif
    default:
        return cudaErrorInvalidValue;
    }
#undef ENTRY
}
