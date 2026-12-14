from pathlib import Path
import onnx as o,numpy as np
from onnx import helper as h,numpy_helper as nh
d=Path(__file__).parent
m=o.load('artifacts/yolo26m-graph-round2/pack.onnx')
nodes={x.name:x for x in m.graph.node}
w={a.name:a for a in m.graph.initializer}
seq=[]; inputs=[]; outputs=[]; weights=[]
for level in range(3):
 for index in range(2):
  p=f"/model.23/one2one_cv3.{level}/one2one_cv3.{level}.{index}/one2one_cv3.{level}.{index}.0/"
  conv,sig,mul=[nodes[p+k] for k in ['conv/Conv','act/Sigmoid','act/Mul']]
  ww=[w[x] for x in conv.input[1:]]
  weights.extend(ww)
  W,B=[nh.to_array(x) for x in ww]
  C=len(B)
  H=80>>level
  nhw=np.vstack([W.reshape(C,9).T,B[None,:]])
  weights.append(nh.from_array(nhw,p+'coeff'))
  plugin=h.make_node('YoloDwSilu',[conv.input[0],p+'coeff'],[p+'fused'],name=p+'dw',domain='yolo.deploy')
  def spec(n):return h.make_tensor_value_info(n,o.TensorProto.FLOAT,[1,C,H,H])
  seq.extend([conv,sig,mul,plugin])
  inputs.append(spec(conv.input[0]))
  outputs.extend([spec(v) for v in [conv.output[0],mul.output[0],p+'fused']])
  np.save(d/f'coeff{level}{index}.npy',nhw)
g=h.make_graph(seq,'six',inputs,outputs,initializer=weights)
m.graph.CopyFrom(g)
o.checker.check_model(m)
o.save(m,d/'six.onnx')
