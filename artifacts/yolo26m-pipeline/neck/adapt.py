from pathlib import Path
s=Path('tools/engine_plugins/sweep40.py').read_text()
s=s.replace('import numpy as np','import numpy as np\nimport onnx\nfrom onnx import numpy_helper\nimport hashlib')
s=s.replace('def sweep(cuda, entry, rng, split):','''def sweep(cuda, entry, rng, split, coeff, modes, reference, args):
    PIXELS = 1600 if split==61 else 6400
    OUTPUTS = 512 if split==61 else 256
    n1=PIXELS*128 if split!=76 else PIXELS*256
    n2=PIXELS*512 if split!=76 else PIXELS*128
    MODES=modes''')
s=s.replace('def upload(count):\n            host = (rng.standard_normal(count, dtype=np.float32) * 0.1).astype(np.float16)','''def upload(count,host=None):
            if host is None:
                host = rng.standard_normal(count, dtype=np.float32).astype(np.float16)
            assert host.dtype==np.float16 and host.size==count''')
s=s.replace('left = upload(PIXELS * split)','left = upload(n1)').replace('right = upload(PIXELS * (INPUTS - split))','right = upload(n2)').replace('weights = upload((INPUTS + 1) * OUTPUTS)','weights = upload(coeff.size,coeff)')
s=s.replace('expected = read_bits(0)','expected = read_bits(reference)').replace('rounds = time_rounds(cuda, stream, launches, start, stop, TIMING)','rounds = time_rounds(cuda, stream, launches, start, stop, args)').replace('return {"median_us": medians, "rounds": rounds}','return {"median_us": medians, "rounds": rounds, "values": expected.size, "reference": reference, "reference_sha256":hashlib.sha256(expected).hexdigest(), "bit_exact":True}')
s=s[:s.index('    args = parser.parse_args()')]+'''    parser.add_argument("--layer",type=int,required=True)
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
'''
Path('artifacts/yolo26m-pipeline/neck/bench.py').write_text(s)
