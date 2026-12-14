from pathlib import Path
import onnx as o,numpy as np
from onnx import helper as h,numpy_helper as nh
d=Path(__file__).parent
m=o.load('artifacts/yolo26m-graph-round2/pack.onnx')
p='/model.23/one2one_cv3.0/one2one_cv3.0.0/one2one_cv3.0.0.0/'
nodes={x.name:x for x in m.graph.node}
w={a.name:a for a in m.graph.initializer}
conv,sig,mul=[nodes[p+k] for k in ['conv/Conv','act/Sigmoid','act/Mul']]
weights=[w[x] for x in conv.input[1:]]
W,B=[nh.to_array(x) for x in weights]
nhw=np.vstack([W.reshape(256,9).T,B[None,:]])
weights.append(nh.from_array(nhw,'coeff'))
plugin=h.make_node('YoloDwSilu',[conv.input[0],'coeff'],['fused'],name='dw',domain='yolo.deploy')
def spec(n):return h.make_tensor_value_info(n,o.TensorProto.FLOAT,[1,256,80,80])
g=h.make_graph([conv,sig,mul,plugin],'tiny',[spec(conv.input[0])],[spec(v) for v in [conv.output[0],mul.output[0],'fused']],initializer=weights)
m.graph.CopyFrom(g)
o.checker.check_model(m)
o.save(m,d/'tiny.onnx')
np.save(d/'coeff.npy',nhw)
