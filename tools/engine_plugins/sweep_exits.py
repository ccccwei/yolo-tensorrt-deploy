r"""Measure the split-input FP16 exit projections of model.2 and model.4.

Build both widths from the repository root, then run one GPU job at a time:

    work=$(mktemp -d)
    for split in 128 256; do
        nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
            -DEXIT_SPLIT="$split" tools/engine_plugins/projections/sweep_exits.cu \
            -o "$work/exit-$split.so"
        .venv-export/bin/python tools/engine_plugins/sweep_exits.py \
            "$work/exit-$split.so" "$work/results-$split" "$split"
    done

For a quick check add -DEXIT_SMOKE to nvcc and --modes 0 24 to Python.
Mode 0 is the bitwise reference on one random input and coefficient set.
These isolated timings do not measure the full TensorRT graph.
"""

import argparse
import ctypes as ct
import json
import statistics
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np

if __package__:
    from .check_narrow import cuda_call
    from .check_projections import time_rounds
else:
    from check_narrow import cuda_call
    from check_projections import time_rounds


MODE_COUNT = 165
LAUNCH_OUT_OF_RESOURCES = 701


def sweep(cuda, entry, args):
    split = args.split
    pixels = 160 * 160 if split == 128 else 80 * 80
    inputs = split + split // 2
    outputs = split * 2
    # The two original sweeps were independent processes with the same seed.
    rng = np.random.default_rng(23)

    with ExitStack() as stack:

        def create(make, destroy, *params):
            ptr = ct.c_void_p()
            cuda_call(make, ct.byref(ptr), *params)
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
            ptr = allocate(count)
            cuda_call(cuda.cudaMemcpy, ptr, ct.c_void_p(host.ctypes.data), ct.c_size_t(host.nbytes), 1)
            return ptr

        left = upload(pixels * split)
        right = upload(pixels * (inputs - split))
        weights = upload((inputs + 1) * outputs)
        output = allocate(pixels * outputs)

        def launch(mode, *, probe=False):
            status = entry(split, mode, left, right, weights, output, stream)
            if probe and status == LAUNCH_OUT_OF_RESOURCES:
                # invoke() uses cudaPeekAtLastError. Clear this launch error so
                # the next candidate cannot accidentally inherit it.
                cuda.cudaGetLastError()
                return False
            if status:
                raise RuntimeError(f"Split {split}, mode {mode}: CUDA launch error {status}")
            return True

        def read_bits(mode, *, probe=False):
            host = np.empty((pixels, outputs), dtype=np.float16)
            size = ct.c_size_t(host.nbytes)
            # Poison unwritten outputs with NaNs before each correctness check.
            cuda_call(cuda.cudaMemsetAsync, output, 255, size, stream)
            if not launch(mode, probe=probe):
                return None
            cuda_call(cuda.cudaMemcpyAsync, ct.c_void_p(host.ctypes.data), output, size, 2, stream)
            cuda_call(cuda.cudaStreamSynchronize, stream)
            if not np.isfinite(host).all():
                raise ValueError(f"Split {split}, mode {mode}: non-finite output")
            return host.view(np.uint16)

        reference = read_bits(0)
        skipped = []
        launches = {}
        for mode in args.modes:
            actual = read_bits(mode, probe=True)
            if actual is None:
                skipped.append(mode)
                continue
            differences = np.count_nonzero(actual != reference)
            if differences:
                raise ValueError(f"Split {split}, mode {mode}: {differences} FP16 bit mismatches")
            launches[mode] = partial(launch, mode)

        if not launches:
            raise RuntimeError(f"No launchable modes for split {split}, CUDA 701 at {skipped}")
        rounds = time_rounds(cuda, stream, launches, start, stop, args)
        medians = {mode: round(statistics.median(r[mode] for r in rounds), 3) for mode in launches}
        # The initial 128-channel report had no skipped modes or skip_701 key.
        result = {"skip_701": skipped} if skipped else {}
        result.update(median_us=medians, rounds=rounds)
        return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("library", type=Path, help="Shared object compiled with the matching EXIT_SPLIT")
    parser.add_argument("output", type=Path, help="New directory for join-128.json or join-256.json")
    parser.add_argument("split", type=int, choices=(128, 256), help="Channel count of the left input")
    parser.add_argument("--modes", type=int, nargs="+", default=range(MODE_COUNT), help="Mode IDs, 0–164")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=60)
    args = parser.parse_args()
    if not args.library.is_file():
        parser.error(f"Missing library {args.library}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if len(set(args.modes)) != len(args.modes) or any(not 0 <= m < MODE_COUNT for m in args.modes):
        parser.error("Select unique mode IDs in the range 0–164")
    if min(args.rounds, args.iterations, args.warmup) < 1:
        parser.error("Warmup, rounds and iterations must be positive")

    library = ct.CDLL(str(args.library.resolve()))
    library.run.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 5
    library.run.restype = ct.c_int
    cuda = ct.CDLL("libcudart.so")
    args.output.mkdir(parents=True, exist_ok=False)
    result = sweep(cuda, library.run, args)
    with (args.output / f"join-{args.split}.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")

    medians = result["median_us"]
    best = min(medians, key=medians.get)
    print(f"{args.split}+{args.split // 2}: mode {best}, {medians[best]:.3f} us, "
          f"{len(medians)} modes bit-exact to mode 0")
    if "skip_701" in result:
        print(f"Skipped modes with CUDA error 701: {result['skip_701']}")


if __name__ == "__main__":
    main()
