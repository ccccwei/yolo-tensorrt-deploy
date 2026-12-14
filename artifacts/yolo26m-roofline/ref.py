import numpy as np, onnx as o, tensorrt as trt, ctypes as ct, json, sys
from pathlib import Path
d=Path(__file__).parent
c=ct.CDLL('libcudart.so')
logger=trt.Logger(trt.Logger.ERROR)
runtime=trt.Runtime(logger)
builder=trt.Builder(logger)
lib=ct.CDLL(str(d/'libnarrow.so'),mode=ct.RTLD_GLOBAL)
m=o.load(d/'narrow.onnx')
for v in m.graph.initializer:
 if v.name.startswith('/model.2/m.0/m/m.0/'):
  o.numpy_helper.to_array(v).astype('f2').tofile(d/('coef'+v.name.split('/')[-2]+'.bin'))
for res in [False,True]:
 for new in [False, True]:
  m=o.load(d/'narrow.onnx' if new else d.parent/'yolo26m-sub3/selected/optimized.onnx')
  g=m.graph
  prefix='/model.2/m.0/m/m.0/'
  sub=prefix+('cv2/' if res else 'cv1/')
  ns=[n for n in g.node if n.name.startswith(sub) or (res and n.name==prefix+'Add')]
  weights=[w for w in g.initializer if w.name in {x for n in ns for x in n.input}]
  ins=[ns[0].input[0]]
  if res:ins.append('/model.2/m.0/cv1/act/Mul_output_0')
  value=lambda name:o.helper.make_tensor_value_info(name,o.TensorProto.FLOAT,[1,32,160,160])
  graph=o.helper.make_graph(ns,'test',list(map(value,ins)),[value(ns[-1].output[0])],weights)
  tiny=o.helper.make_model(graph,opset_imports=m.opset_import,ir_version=m.ir_version)
  tag=('add' if res else 'plain')+('-new' if new else '-old')
  net=builder.create_network(1)
  parser=trt.OnnxParser(net, logger)
  assert parser.parse(tiny.SerializeToString())
  config=builder.create_builder_config()
  config.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
  config.set_flag(trt.BuilderFlag.FP16)
  for t in [net.get_input(i) for i in range(net.num_inputs)]+[net.get_output(0)]:
   t.dtype=trt.float16
   t.allowed_formats=1<<int(trt.TensorFormat.HWC8)
  cache=config.create_timing_cache((d.parent/'yolo26m-sub3/selected/fast.cache').read_bytes())
  config.set_timing_cache(cache,False)
  plan=builder.build_serialized_network(net,config)
  assert plan
  eng=runtime.deserialize_cuda_engine(plan)
  (d/(tag+'.plan')).write_bytes(bytes(plan))
  print(tag,[(l['Name'],l.get('TacticValue')) for l in json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))['Layers']],flush=True)
  ctx=eng.create_execution_context()
  a=[np.empty((160,160,32),dtype=np.float16) for i in range(eng.num_bindings)]
  ptr=[ct.c_void_p() for _ in a]
  rng=np.random.default_rng(23)
  for i,z in enumerate(a):
   assert c.cudaMalloc(ct.byref(ptr[i]),z.nbytes)==0
   if i<len(ins):
    z[:]=rng.normal(0,1,z.shape)
    z.tofile(d/f'input{i}.bin')
    assert c.cudaMemcpy(ptr[i],ct.c_void_p(z.ctypes.data),z.nbytes,1)==0
  assert ctx.execute_v2([v.value for v in ptr])
  assert c.cudaMemcpy(ct.c_void_p(a[-1].ctypes.data),ptr[-1],a[-1].nbytes,2)==0
  a[-1].tofile(d/f'{tag}.bin')
  for p in ptr: assert c.cudaFree(p)==0
  if new:
   dif=a[-1].astype(float)-prev
   print('mismatch',np.count_nonzero(dif),np.abs(dif).mean(),np.max(np.abs(dif)),a[-1][3,9,:10],prev[3,9,:10])
  else:prev=a[-1].astype(float)
