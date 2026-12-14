"""Replace inner C3k half-width inputs with zero-prefixed 1x1 weights to remove split stride constraints."""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper as nh, helper as h

def widen(m, indices):
    graph=m.graph
    nodes={n.name:n for n in graph.node}
    weights={w.name:w for w in graph.initializer}
    for index in indices:
        p=f'/model.{index}/'
        split=nodes[p+'Split']
        x=split.input[0]
        assert x==nodes[p+'cv1/act/Mul'].output[0]
        assert list(nodes[p+'Concat'].input)[0]==x
        assert split.op_type=='Split' and split.attribute[0].i==1
        assert all(v.name not in split.output for v in graph.output)
        assert [n.name for n in graph.node if set(split.output).intersection(n.input)]==[p+f'm.0/cv{i}/conv/Conv' for i in (1,2)]
        for i in [1,2]:
            node=nodes[p+f'm.0/cv{i}/conv/Conv']
            inp,key,bias=node.input
            assert inp==split.output[1]
            assert sum(key in n.input for n in graph.node)==1
            w=nh.to_array(weights[key])
            assert w.shape[2:]==(1,1)
            channels=w.shape[1]
            assert weights[nodes[p+'cv1/conv/Conv'].input[1]].dims[0]==2*channels
            assert np.array_equal(nh.to_array(next(n for n in graph.node if split.input[1] in n.output).attribute[0].t),[channels,channels])
            weights[key].CopyFrom(nh.from_array(np.concatenate((np.zeros_like(w),w),axis=1),key))
            node.input[0]=x
        graph.node.remove(split)
    onnx.checker.check_model(m)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('indices',nargs='+',type=int)
    args=parser.parse_args()
    model=onnx.load(args.source)
    widen(model,args.indices)
    with args.output.open('xb') as f:f.write(model.SerializeToString())
