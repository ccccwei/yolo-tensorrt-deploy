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
import onnx
from onnx import numpy_helper
import hashlib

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


def sweep(cuda, entry, rng, split, coeff, modes, reference, args):
    PIXELS = 1600 if split==61 else 6400
    OUTPUTS = 512 if split==61 else 256
    n1=PIXELS*128 if split!=76 else PIXELS*256
    n2=PIXELS*512 if split!=76 else PIXELS*128
    MODES=modes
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

        def upload(count,host=None):
            if host is None:
                host = rng.standard_normal(count, dtype=np.float32).astype(np.float16)
            assert host.dtype==np.float16 and host.size==count
            device = allocate(count)
            cuda_call(cuda.cudaMemcpy, device, ct.c_void_p(host.ctypes.data), ct.c_size_t(host.nbytes), 1)
            return device

        left = upload(n1)
        right = upload(n2)
        weights = upload(coeff.size,coeff)
        output = allocate(PIXELS * OUTPUTS)

        def launch(mode):
            status = entry(split, mode, left, right, weights, output, stream)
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

        expected = read_bits(reference)
        for mode in MODES:
            differences = np.count_nonzero(read_bits(mode) != expected)
            if differences:
                raise ValueError(f"Split {split}, mode {mode}: {differences} FP16 bit mismatches")

        launches = {mode: partial(launch, mode) for mode in MODES}
        rounds = time_rounds(cuda, stream, launches, start, stop, args)
        medians = {mode: round(statistics.median(r[mode] for r in rounds), 3) for mode in MODES}
        return {"median_us": medians, "rounds": rounds, "values": expected.size, "reference": reference, "reference_sha256":hashlib.sha256(expected).hexdigest(), "bit_exact":True}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("library", type=Path, help="Compiled sweep40.so")
    parser.add_argument("output", type=Path, help="New directory for join-512.json and join-256.json")
    parser.add_argument("--layer",type=int,required=True)
    parser.add_argument("--modes",type=int,nargs="+",required=True)
    parser.add_argument("--ref",type=int,required=True)
    parser.add_argument("--rounds",type=int,default=5)
    parser.add_argument("--iterations",type=int,default=130)
    parser.add_argument("--warmup",type=int,default=30)
    parser.add_argument("--seed",type=int,default=23)
    parser.add_argument("--model",type=Path,default="artifacts/yolo26m-fusion/selected/optimized.onnx")
    args = parser.parse_args()
    path={61:"/model.13/cv1/",69:"/model.16/cv1/",76:"/model.16/cv2/"}[args.layer]
    coeff=next(numpy_helper.to_array(t).astype(np.float16) for t in onnx.load(args.model).graph.initializer if t.name==path+"projection_coefficients")
    library=ct.CDLL(str(args.library.resolve()))
    library.run.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 5
    library.run.restype = ct.c_int
    cuda = ct.CDLL("libcudart.so")
    rng = np.random.default_rng(args.seed)
    result=sweep(cuda,library.run,rng,args.layer,coeff,args.modes,args.ref,args)
    result["args"]={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    medians=result["median_us"]
    print(args.layer,args.ref,medians[args.ref],sorted(medians.items(),key=lambda v:v[1])[:9])
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
