r"""Compare FP16 split-input projection tiles at 40x40.

Run from the repository root with an unused output directory:

    work=$(mktemp -d)
    nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
        tools/engine_plugins/projections/sweep40.cu -o "$work/sweep40.so"
    .venv-export/bin/python tools/engine_plugins/sweep40.py "$work/sweep40.so" "$work/results"

For the extended 87-tile sweep build one shared object per layout:

    work=$(mktemp -d)
    for split in 256 512; do
        nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
            -DPADDED_SPLIT="$split" tools/engine_plugins/projections/sweep40.cu -o "$work/pad$split.so"
        .venv-export/bin/python tools/engine_plugins/sweep40.py \
            "$work/pad$split.so" "$work/pad$split" --padded "$split"
    done

The reference is configuration 0 on identical random tensors. This checks tile
equivalence only. It does not establish equivalence to the TensorRT engine.
Extended mode 0 corresponds to mode 16 of the original 18-tile sweep.
"""

import argparse
import ctypes as ct
import json
import statistics
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if __package__:
    from .check_narrow import cuda_call
    from .check_projections import time_rounds
else:
    from check_narrow import cuda_call
    from check_projections import time_rounds


PIXELS = 40 * 40
INPUTS = 768
OUTPUTS = 512
MODES = range(18)
TIMING = SimpleNamespace(warmup=40, rounds=7, iterations=200)
PADDED_MODES = range(87)
PADDED_TIMING = SimpleNamespace(warmup=10, rounds=7, iterations=140)
LAUNCH_OUT_OF_RESOURCES = 701


def sweep(cuda, entry, rng, split, *, padded=False, modes=None, timing=None):
    if modes is None:
        modes = PADDED_MODES if padded else MODES
    if timing is None:
        timing = PADDED_TIMING if padded else TIMING
    with ExitStack() as stack:

        def create(make, destroy, *args):
            ptr = ct.c_void_p()
            cuda_call(make, ct.byref(ptr), *args)
            stack.callback(cuda_call, destroy, ptr)
            return ptr

        stream = create(cuda.cudaStreamCreate, cuda.cudaStreamDestroy)
        start = create(cuda.cudaEventCreate, cuda.cudaEventDestroy)
        stop = create(cuda.cudaEventCreate, cuda.cudaEventDestroy)

        def allocate(count):
            size = ct.c_size_t(count * np.dtype(np.float16).itemsize)
            return create(cuda.cudaMalloc, cuda.cudaFree, size)

        def upload(count):
            host = (rng.standard_normal(count, dtype=np.float32) * 0.1).astype(np.float16)
            device = allocate(count)
            cuda_call(cuda.cudaMemcpy, device, ct.c_void_p(host.ctypes.data), ct.c_size_t(host.nbytes), 1)
            return device

        left = upload(PIXELS * split)
        right = upload(PIXELS * (INPUTS - split))
        weights = upload((INPUTS + 1) * OUTPUTS)
        output = allocate(PIXELS * OUTPUTS)

        def launch(mode, *, probe=False):
            status = entry(split, mode, left, right, weights, output, stream)
            if padded and probe and status == LAUNCH_OUT_OF_RESOURCES:
                # invoke() uses cudaPeekAtLastError. Clear this rejected launch
                # before checking the next mode. Timing errors remain fatal.
                cuda.cudaGetLastError()
                return False
            if status:
                raise RuntimeError(f"Split {split}, mode {mode}: CUDA launch error {status}")
            return True

        def read_bits(mode, *, probe=False):
            host = np.empty((PIXELS, OUTPUTS), np.float16)
            size = ct.c_size_t(host.nbytes)
            # Poison unwritten elements with NaNs. All copies are outside the timed region.
            cuda_call(cuda.cudaMemsetAsync, output, 255, size, stream)
            if not launch(mode, probe=probe):
                return None
            cuda_call(cuda.cudaMemcpyAsync, ct.c_void_p(host.ctypes.data), output, size, 2, stream)
            cuda_call(cuda.cudaStreamSynchronize, stream)
            if not np.isfinite(host).all():
                raise ValueError(f"Split {split}, mode {mode}: non-finite output")
            return host.view(np.uint16)

        expected = read_bits(0)
        skipped = []
        launches = {}
        for mode in modes:
            actual = read_bits(mode, probe=True)
            if actual is None:
                skipped.append(mode)
                continue
            differences = np.count_nonzero(actual != expected)
            if differences:
                raise ValueError(f"Split {split}, mode {mode}: {differences} FP16 bit mismatches")
            launches[mode] = partial(launch, mode)

        if not launches:
            raise RuntimeError(f"No launchable modes for split {split}, CUDA 701 at {skipped}")
        rounds = time_rounds(cuda, stream, launches, start, stop, timing)
        medians = {mode: round(statistics.median(r[mode] for r in rounds), 3) for mode in launches}
        result = {"skip_701": skipped} if padded else {}
        result.update(median_us=medians, rounds=rounds)
        return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("library", type=Path, help="Compiled sweep40.so")
    parser.add_argument("output", type=Path, help="New directory for join-<split>.json reports")
    parser.add_argument("--padded", type=int, choices=(256, 512), help="Width compiled with PADDED_SPLIT")
    parser.add_argument("--modes", type=int, nargs="+", help="Subset of mode IDs to time")
    parser.add_argument("--rounds", type=int, help="Override the number of timing rounds")
    parser.add_argument("--iterations", type=int, help="Override the number of launches per round")
    args = parser.parse_args()
    valid = PADDED_MODES if args.padded else MODES
    if args.modes and (len(set(args.modes)) != len(args.modes) or any(m not in valid for m in args.modes)):
        parser.error(f"Select unique mode IDs between 0 and {valid.stop - 1}")
    if any(n is not None and n < 1 for n in (args.rounds, args.iterations)):
        parser.error("Rounds and iterations must be positive")
    default = PADDED_TIMING if args.padded else TIMING
    timing = SimpleNamespace(warmup=default.warmup, rounds=args.rounds or default.rounds,
                             iterations=args.iterations or default.iterations)
    if not args.library.is_file():
        parser.error(f"Missing library {args.library}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    library = ct.CDLL(str(args.library.resolve()))
    width = library.padded_split() if hasattr(library, "padded_split") else None
    if width != args.padded:
        parser.error("Use --padded only with the corresponding PADDED_SPLIT library")
    library.run.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 5
    library.run.restype = ct.c_int
    cuda = ct.CDLL("libcudart.so")
    args.output.mkdir(parents=True, exist_ok=False)
    # The original sweep advances a single generator across both layouts.
    # The extended sweep runs each layout independently with the same seed.
    rng = np.random.default_rng(23)
    for split in ((args.padded,) if args.padded else (512, 256)):
        result = sweep(cuda, library.run, rng, split, padded=bool(args.padded), modes=args.modes, timing=timing)
        with (args.output / f"join-{split}.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        medians = result["median_us"]
        best = min(medians, key=medians.get)
        print(
            f"{split}+{INPUTS - split}: mode {best}, {medians[best]:.3f} us, "
            f"all {len(medians)} modes bit-exact to mode 0",
            flush=True,
        )
        if result.get("skip_701"):
            print(f"Skipped modes with CUDA error 701: {result['skip_701']}")


if __name__ == "__main__":
    main()
