r"""Compare 18 FP16 split-input projection tiles for each 40x40 channel layout.

Run from the repository root with an unused output directory:

    work=$(mktemp -d)
    nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
        tools/engine_plugins/projections/sweep40.cu -o "$work/sweep40.so"
    .venv-export/bin/python tools/engine_plugins/sweep40.py "$work/sweep40.so" "$work/results"

The reference is configuration 0 on identical random tensors. This checks tile
equivalence only. It does not establish equivalence to the TensorRT engine.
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


def sweep(cuda, entry, rng, split):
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
        right=upload(PIXELS*split//4); other=upload(PIXELS*split//4); temp=allocate(PIXELS*split//2); wi=upload((split//2+1)*split//2)
        weights = upload((INPUTS + 1) * OUTPUTS)
        output = allocate(PIXELS * OUTPUTS)

        def launch(mode):
            status = entry(mode,left,right,other,wi,weights,temp,output,stream)
            if status:
                raise RuntimeError(f"Split {split}, mode {mode}: CUDA launch error {status}")

        def read_bits(mode):
            host = np.empty((PIXELS, OUTPUTS), np.float16)
            size = ct.c_size_t(host.nbytes)
            # Poison unwritten elements with NaNs. All copies are outside the timed region.
            cuda_call(cuda.cudaMemsetAsync, output, 255, size, stream)
            launch(mode)
            cuda_call(cuda.cudaMemcpyAsync, ct.c_void_p(host.ctypes.data), output, size, 2, stream)
            cuda_call(cuda.cudaStreamSynchronize, stream)
            if not np.isfinite(host).all():
                raise ValueError(f"Split {split}, mode {mode}: non-finite output")
            return host.view(np.uint16)

        expected = read_bits(0)
        ok=[]
        refused=[]
        for mode in MODES:
            try: val=read_bits(mode)
            except RuntimeError as e:
                if 'error 701' not in str(e): raise
                print(e); cuda.cudaGetLastError()
                refused.append(mode);continue
            ok.append(mode)
            differences = np.count_nonzero(val != expected)
            if differences:
                raise ValueError(f"Split {split}, mode {mode}: {differences} FP16 bit mismatches")

        launches = {mode: partial(launch, mode) for mode in ok}
        rounds = time_rounds(cuda, stream, launches, start, stop, TIMING)
        medians = {mode: round(statistics.median(r[mode] for r in rounds), 3) for mode in ok}
        return {"skip_701":refused,"median_us": medians, "rounds": rounds}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("library", type=Path, help="Compiled sweep40.so")
    parser.add_argument("output", type=Path, help="New directory for join-512.json and join-256.json")
    parser.add_argument('split',type=int)
    parser.add_argument('--modes',type=int,nargs='+')
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--iterations',type=int,default=60)
    args=parser.parse_args()
    if not args.library.is_file():
        parser.error(f"Missing library {args.library}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    library = ct.CDLL(str(args.library.resolve()))
    library.run.argtypes = [ct.c_int] + [ct.c_void_p] * 8
    library.run.restype = ct.c_int
    cuda = ct.CDLL("libcudart.so")
    args.output.mkdir(parents=True, exist_ok=False)
    # Advance one generator across both layouts in the original order.
    rng = np.random.default_rng(23)
    for split in [args.split]:
        global INPUTS,OUTPUTS,PIXELS,MODES,TIMING
        INPUTS=split*3//2; OUTPUTS=split*2; PIXELS=25600 if split==128 else 6400
        MODES=args.modes or range(70 if split==128 else 61)
        TIMING=SimpleNamespace(warmup=10, rounds=args.rounds, iterations=args.iterations)
        result = sweep(cuda, library.run, rng, split)
        with (args.output / f"join-{split}.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        medians = result["median_us"]
        best = min(medians, key=medians.get)
        print('base',medians[0], sorted(medians.items(),key=lambda t:t[1])[:10],flush=True)
        print(
            f"{split}+{INPUTS - split}: mode {best}, {medians[best]:.3f} us, "
            f"all {len(medians)} modes bit-exact to mode 0",
            flush=True,
        )


if __name__ == "__main__":
    main()
