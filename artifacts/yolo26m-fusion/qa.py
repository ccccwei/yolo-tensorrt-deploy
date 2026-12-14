from pathlib import Path
d=Path('tools/engine_plugins')
p=d/'check_narrow.py'
s=p.read_text()
s=s.replace('The timing cache is read only.', 'For --mid, the reference directory supplies ptail.onnx, engines/ptail.layers.json\nand engines/ptail.cache for model.4 and model.16. The timing cache is read only.')
s=s.replace('HWC = (160, 160, 32)','MID_SHAPE = (1, 64, 80, 80)')
s=s.replace('def extract(model, kernel, plugin):\n    block, residual = divmod(kernel - 6, 2)\n    root = f"/model.2/m.0/m/m.{block}/"', '''def extract(model, kernel, plugin, mid=False):
    if mid:
        layer, first = (4, 15) if kernel < 80 else (16, 83)
    else:
        layer, first = 2, 6
    shape = MID_SHAPE if mid else SHAPE
    block, residual = divmod(kernel - first, 2)
    root = f"/model.{layer}/m.0/m/m.{block}/"''')
s=s.replace('[("yolo.deploy", "YoloNarrow")]','[("yolo.deploy", "YoloMid" if mid else "YoloNarrow")]').replace('TensorProto.FLOAT, SHAPE','TensorProto.FLOAT, shape')
s=s.replace('def run(cuda, trt, engine, inputs, output, seed, count):','def run(cuda, trt, engine, inputs, output, seed, count, shape=SHAPE):')
s=s.replace('    bindings = [engine.get_binding_name','    hwc = (shape[2], shape[3], shape[1])\n    bindings = [engine.get_binding_name')
s=s.replace('np.prod(HWC)','np.prod(hwc)').replace('!= SHAPE','!= shape').replace('HWC8 {SHAPE}','HWC8 {shape}').replace('*HWC)', '*hwc)').replace('0, 1, HWC)', '0, 1, hwc)')
s=s.replace('    paths = [args.selected / name for name in ("optimized.onnx", "fast.layers.json", "fast.cache")]','''    if args.mid:
        files = ("ptail.onnx", "engines/ptail.layers.json", "engines/ptail.cache")
        kernels, shape, kind = (*range(15, 19), *range(83, 87)), MID_SHAPE, "YoloMid"
    else:
        files = ("optimized.onnx", "fast.layers.json", "fast.cache")
        kernels, shape, kind = range(6, 10), SHAPE, "YoloNarrow"
    paths = [args.selected / name for name in files]''')
s=s.replace('for kernel in range(6, 10):','for kernel in kernels:').replace('extract(base, kernel, False)','extract(base, kernel, False, args.mid)').replace('extract(candidate, kernel, True)','extract(candidate, kernel, True, args.mid)')
s=s.replace('output, args.seed, args.samples)','output, args.seed, args.samples, shape)').replace('get("PluginType") == "YoloNarrow"','get("PluginType") == kind').replace('missing YoloNarrow plugin','missing {kind} plugin')
s=s.replace('    parser.add_argument("--seed"','    parser.add_argument("--mid", action="store_true", help="Check the eight 80x80x64 YoloMid kernels")\n    parser.add_argument("--seed"')
p.write_text(s)
p=d/'check_projection_graph.py'
s=p.read_text().replace('    "neck": (','''    "up40": ("/model.13/cv1/Projection", ["/model.13/cv1/"],
             ["/model.11/Constant", "/model.11/Resize", "/model.12/Concat"]),
    "entry4": ("/model.4/cv1/Projection", ["/model.4/cv1/"], []),
    "join19": ("/model.19/cv1/Projection", ["/model.19/cv1/"], ["/model.18/Concat"]),
    "neck": (''')
s=s.replace('\n\ndef extract(src, dst, shapes, case):','''
for index in (4, 6, 13, 19):
    prefix = f"/model.{index}/"
    root = prefix + "m.0/"
    CASES[f"dual{index}"] = (root+"Dual", [root+"cv1/", root+"cv2/"], [])
    CASES[f"inner{index}"] = (root+"cv3/Projection", [root+"cv3/"], [root+"Concat"])
    CASES[f"exit{index}"] = (prefix+"cv2/Projection", [prefix+"cv2/"], [prefix+"Concat"])


def extract(src, dst, shapes, case):''')
p.write_text(s)
p=d/'fuse_mid.py'
s=p.read_text().replace('DOMAIN = "yolo.deploy"','''if __package__:
    from .check_projections import fp16
    from .plugin_shapes import DOMAIN
else:
    from check_projections import fp16
    from plugin_shapes import DOMAIN''')
s=s[:s.index('    if not np.isfinite(packed)')]+'''    # Preserve half-way rounding used by the native TensorRT convolution.
    return fp16(packed, "away").astype(np.float32)
'''+s[s.index('\n\ndef rewrite'):]
p.write_text(s)
