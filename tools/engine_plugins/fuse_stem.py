"""Fuse the fixed 640x640 RGB input projection and SiLU of YOLO26m on SM86."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def rewrite(model):
    onnx.checker.check_model(model)
    graph = model.graph
    opsets = {op.domain: op.version for op in model.opset_import}
    if len(graph.input) != 1 or opsets.get("") != 16 or opsets.get("yolo.deploy", 1) != 1:
        raise ValueError("Expected a single-input opset 16 export")
    image = graph.input[0]
    tensor = image.type.tensor_type
    if (tensor.elem_type != TensorProto.FLOAT or [d.dim_value for d in tensor.shape.dim] != [1, 3, 640, 640]):
        raise ValueError("Expected NCHW FP32 [1,3,640,640]")
    conv, sigmoid, mul = graph.node[:3]
    uses = Counter(name for node in graph.node for name in node.input)
    uses.update(v.name for v in graph.output)
    if (any(node.domain for node in (conv, sigmoid, mul)) or conv.op_type != "Conv"
            or conv.name != "/model.0/conv/Conv" or len(conv.input) != 3 or conv.input[0] != image.name
            or {a.name: helper.get_attribute_value(a) for a in conv.attribute} != {
                "group": 1, "kernel_shape": [3, 3], "strides": [2, 2],
                "pads": [1, 1, 1, 1], "dilations": [1, 1]}
            or sigmoid.op_type != "Sigmoid" or list(sigmoid.input) != list(conv.output)
            or mul.op_type != "Mul" or list(mul.input) != [conv.output[0], sigmoid.output[0]]
            or uses[conv.output[0]] != 2 or uses[sigmoid.output[0]] != 1):
        raise ValueError("Expected an isolated 3x3 stride-2 convolution followed by SiLU")
    params = {w.name: w for w in graph.initializer}
    weight, bias = [params[key] for key in conv.input[1:]]
    if (list(weight.dims) != [64, 3, 3, 3] or list(bias.dims) != [64]
            or any(t.data_type != TensorProto.FLOAT or uses[t.name] != 1 for t in (weight, bias))):
        raise ValueError("Expected unshared FP32 RGB filters and bias")
    # Three groups of four spatial taps, each holding RGB plus one zero lane.
    # Flatten so each warp reads 8 filters x 4 taps as contiguous uint2 values.
    packed = np.zeros((3, 64, 4, 4), dtype=np.float32)
    filters = numpy_helper.to_array(weight).transpose(2, 3, 0, 1).reshape(9, 64, 3)
    for tap, values in enumerate(filters):
        packed[tap // 4, :, tap % 4, :3] = values
    coefficients = np.concatenate((packed.ravel(), numpy_helper.to_array(bias)))
    if not np.isfinite(coefficients).all() or np.max(np.abs(coefficients)) > 65504:
        raise ValueError("Expected finite coefficients in FP16 range")
    coeff_name = "/model.0/stem_coefficients"
    plugin = helper.make_node("YoloRgbStem", [image.name, coeff_name], list(mul.output),
                              name="/model.0/RgbStem", domain="yolo.deploy")
    graph.initializer.remove(weight)
    graph.initializer.remove(bias)
    graph.initializer.append(numpy_helper.from_array(coefficients, coeff_name))
    del graph.node[:3]
    graph.node.insert(0, plugin)
    if "yolo.deploy" not in opsets:
        model.opset_import.append(helper.make_opsetid("yolo.deploy", 1))
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    payload = rewrite(onnx.load(args.source)).SerializeToString()
    with args.candidate.open("xb") as output:
        output.write(payload)
