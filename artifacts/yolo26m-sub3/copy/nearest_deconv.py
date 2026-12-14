"""Represent 2x nearest-neighbor as non-overlapping per-channel 2x2 transposed convolution."""
from pathlib import Path
import argparse
import onnx
import numpy as np
from onnx import helper as h, numpy_helper as nh

def replace(model):
    graph=model.graph
    names={n.name:n for n in graph.node}
    for i in (11,14):
        p=f'/model.{i}/'
        resize=names[p+'Resize']
        scales=names[p+'Constant']
        assert (resize.op_type=='Resize' and len(resize.input)==3 and not resize.input[1] and
                scales.output[0]==resize.input[2] and np.array_equal(nh.to_array(scales.attribute[0].t),[1,1,2,2]))
        attrs={a.name:h.get_attribute_value(a) for a in resize.attribute}
        assert (attrs['mode'],attrs['nearest_mode'],attrs['coordinate_transformation_mode'])==(b'nearest',b'floor',b'asymmetric')
        assert sum(scales.output[0] in n.input for n in graph.node)==1
        kernel=p+'nearest_kernel'
        graph.initializer.append(nh.from_array(np.ones((512,1,2,2),np.float32),name=kernel))
        resize.CopyFrom(h.make_node('ConvTranspose',[resize.input[0],kernel],list(resize.output),
                                     name=p+'NearestDeconv',group=512,kernel_shape=[2,2],strides=[2,2],
                                     pads=[0,0,0,0],dilations=[1,1]))
        graph.node.remove(scales)
    onnx.checker.check_model(model)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    model=onnx.load(args.source)
    replace(model)
    with args.output.open('xb') as f:f.write(model.SerializeToString())
