"""Pad the YOLO26m stem Conv and its RGB input from three channels to eight."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def rewrite(model):
    onnx.checker.check_model(model)
    graph = model.graph
    if not any(op.domain == "" and op.version == 16 for op in model.opset_import):
        raise ValueError("Expected default ONNX opset 16.")
    image = graph.input[0]
    if (len(graph.input) != 1 or image.name != "images" or image.type.tensor_type.elem_type != TensorProto.FLOAT
            or [d.dim_value for d in image.type.tensor_type.shape.dim] != [1, 3, 640, 640]):
        raise ValueError("Expected the static FP32 RGB input images[1,3,640,640].")
    nodes = {n.name: n for n in graph.node}
    conv, sig, mul = [nodes[k] for k in ["/model.0/conv/Conv", "/model.0/act/Sigmoid", "/model.0/act/Mul"]]
    if (conv.domain or conv.op_type != "Conv" or len(conv.input) != 3 or conv.input[0] != image.name
            or {a.name: helper.get_attribute_value(a) for a in conv.attribute} != {
                "dilations": [1, 1], "group": 1, "kernel_shape": [3, 3],
                "pads": [1, 1, 1, 1], "strides": [2, 2]}
            or sig.domain or sig.op_type != "Sigmoid" or list(sig.input) != list(conv.output)
            or mul.domain or mul.op_type != "Mul" or list(mul.input) != [conv.output[0], sig.output[0]]):
        raise ValueError("Expected the original 3x3 stride-2 Conv followed by SiLU.")
    weights = next(w for w in graph.initializer if w.name == conv.input[1])
    bias = next(w for w in graph.initializer if w.name == conv.input[2])
    w = numpy_helper.to_array(weights)
    if (w.dtype != np.float32 or w.shape != (64, 3, 3, 3) or not np.isfinite(w).all()
            or bias.data_type != TensorProto.FLOAT or list(bias.dims) != [64]
            or not np.isfinite(numpy_helper.to_array(bias)).all()
            or sum(list(n.input).count(weights.name) for n in graph.node) != 1
            or any(o.name == weights.name for o in graph.output)):
        raise ValueError("Expected finite, unshared FP32 OIHW [64,3,3,3] weights and [64] bias.")
    pads_name, padded_image, pad_name = "stem_pad/pads", "stem_pad/images8", "stem_pad/Pad"
    names = {w.name for w in graph.initializer} | set(nodes)
    names.update(o for n in graph.node for o in n.output)
    if any(name in names for name in (pads_name, padded_image, pad_name)):
        raise ValueError("Candidate stem name already exists.")
    extended = np.zeros((64, 8, 3, 3), dtype=np.float32)
    extended[:, :3] = w
    weights.CopyFrom(numpy_helper.from_array(extended, weights.name))
    # ONNX Pad lists starts for N,C,H,W, followed by ends for N,C,H,W.
    graph.initializer.append(numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 5, 0, 0], np.int64), pads_name))
    pad_node = helper.make_node("Pad", [image.name, pads_name], [padded_image], name=pad_name, mode="constant")
    conv.input[0] = padded_image
    graph.node.insert(next(i for i, n in enumerate(graph.node) if n.name == conv.name), pad_node)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    serialized = rewrite(onnx.load(args.source)).SerializeToString()
    with args.candidate.open("xb") as stream:
        stream.write(serialized)
