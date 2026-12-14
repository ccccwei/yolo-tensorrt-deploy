import onnx as ox
import sys,numpy as np
from onnx import helper as h, numpy_helper as nh
m=ox.load('artifacts/neck-fusion/defer-fold-grouped.onnx')
g=m.graph
nodes={n.name:n for n in g.node}
weights={t.name:t for t in g.initializer}
remove=set()
replace={}
for index in [2,4,6,8,13,16,19]:
 p=f'/model.{index}/m.0/'
 a,b=[nodes[p+f'cv{i}/conv/Conv'] for i in [1,2]]
 outputs=[nodes[p+f'cv{i}/act/Mul'].output[0] for i in [1,2]]
 for j in [1,2]:
  w=np.concatenate([nh.to_array(weights[n.input[j]]) for n in [a,b]])
  weights[a.input[j]].CopyFrom(nh.from_array(w,a.input[j]))
  g.initializer.remove(weights[b.input[j]])
 remove.update([b.name,p+'cv2/act/Sigmoid',p+'cv2/act/Mul'])
 act=nodes[p+'cv1/act/Mul']
 act.output[0]=p+'joint'
 replace[act.name]=[act,h.make_node('Split',[act.output[0]],outputs,axis=1,name=p+'JointSplit')]
seq=[x for n in g.node if n.name not in remove for x in replace.get(n.name,[n])]
del g.node[:]
g.node.extend(seq)
ox.checker.check_model(m)
ox.save(m,'artifacts/yolo26m-graph-round2/joint.onnx')
