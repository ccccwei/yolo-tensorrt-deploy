from pathlib import Path
import numpy as np
import onnx as ox
from onnx import helper as h,numpy_helper as nh
out=Path(__file__).parent
for variant in ['qkv','hwc']:
 m=ox.load('artifacts/neck-fusion/defer-fold-grouped.onnx')
 g=m.graph
 nodes={n.name:n for n in g.node}
 weights={t.name:t for t in g.initializer}
 seq=[]
 for n in g.node:
  if n.name.endswith('/attn/Reshape') or n.name.endswith('/attn/Constant'):continue
  if not n.name.endswith('/attn/Split'):
   seq.append(n)
   continue
  p=n.name[:-5]
  conv=nodes[p+'qkv/conv/Conv']
  def const(name,vals):
   name=p+name
   g.initializer.append(nh.from_array(np.array(vals,np.int64),name))
   return name
  names=[p+k for k in 'qkv']
  if variant=='qkv':
   idx=np.arange(512).reshape(4,128)
   idx=np.concatenate([i.flatten() for i in np.split(idx,[32,64],axis=1)])
   for name in conv.input[1:]:
    weights[name].CopyFrom(nh.from_array(nh.to_array(weights[name])[idx],name))
   seq.append(h.make_node('Split',[conv.output[0],const('parts',[128,128,256])],names,axis=1,name=n.name))
   for name,dest,dim in zip(names,n.output,[32,32,64]):
    seq.append(h.make_node('Reshape',[name,const(name.split('/')[-1]+'shape',[1,4,dim,400])],[dest],name=name+'view'))
  else:
   seq.append(h.make_node('Transpose',[conv.output[0]],[p+'hwc'],perm=[0,2,3,1],name=p+'layout'))
   seq.append(h.make_node('Reshape',[p+'hwc',const('shape',[1,400,4,128])],[p+'heads'],name=p+'heads'))
   seq.append(h.make_node('Split',[p+'heads',n.input[1]],names,axis=3,name=n.name))
   for name,dest in zip(names,n.output):
    seq.append(h.make_node('Transpose',[name],[dest],perm=[0,2,3,1],name=name+'view'))
 del g.node[:]
 g.node.extend(seq)
 ox.checker.check_model(m,full_check=True)
 ox.save(m,out/(variant+'.onnx'))
