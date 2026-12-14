import onnx as o
from pathlib import Path
gmodel=o.load('artifacts/neck-fusion/defer-fold-grouped.onnx')
g=gmodel.graph
nodes={n.name:n for n in g.node}
new=[]
for n in g.node:
 if '/attn/' in n.name:
  p=n.name.split('/attn/')[0]+'/attn/'
  if n.name[len(p):] in ['Constant','Reshape','Split','Constant_1','Mul','Constant_3','Reshape_2']:continue
 new.append(n)
 if n.name.endswith('/attn/qkv/conv/Conv'):
  new.append(o.helper.make_node('YoloQkvPackHWC8',list(n.output),[nodes[p+'Mul'].output[0],*nodes[p+'Split'].output[1:],nodes[p+'Reshape_2'].output[0]],name=p+'pack',domain='yolo.deploy'))
del g.node[:]
g.node.extend(new)
gmodel.opset_import.append(o.helper.make_opsetid('yolo.deploy',1))
o.checker.check_model(gmodel)
o.save(gmodel,Path(__file__).parent/'pack.onnx')
