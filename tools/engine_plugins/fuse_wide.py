"""Replace twelve 128-channel model.6/model.13/model.19 convolutions with fixed YoloWidePacked plugins."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

if __package__:
    from .check_projections import fp16
    from .plugin_shapes import DOMAIN
else:
    from check_projections import fp16
    from plugin_shapes import DOMAIN


def coefficients(weight, bias):
    """Pack FP16 filters as [group of 32 inputs, tap, output tile, lane, scalar], then bias."""
    if (
        weight.shape != (128, 128, 3, 3)
        or bias.shape != (128,)
        or weight.dtype != np.float32
        or bias.dtype != np.float32
    ):
        raise ValueError("Expected FP32 weights [128,128,3,3] and bias [128]")
    block, tile, lane, q = np.indices((4, 16, 32, 8))
    oc = tile * 8 + lane // 4
    ic = block * 32 + (q // 2) * 8 + (lane % 4) * 2 + q % 2
    order = np.arange(128).reshape(-1, 4, 2, 2).swapaxes(1, 2).ravel()
    filters = weight[order].reshape(128, 128, 9).transpose(2, 0, 1)
    packed = np.concatenate((filters[:, oc, ic].swapaxes(0, 1).ravel(), bias[order]))
    # Preserve half-way rounding used by the native TensorRT convolution.
    return fp16(packed, "away").astype(np.float32)


def rewrite(model):
    onnx.checker.check_model(model)
    graph = model.graph
    if {op.domain: op.version for op in model.opset_import} != {"": 16, DOMAIN: 1}:
        raise ValueError("Expected the optimized opset 16 YOLO26m graph with yolo.deploy v1")
    for tensors, dims in ((graph.input, [1, 3, 640, 640]), (graph.output, [1, 300, 6])):
        if len(tensors) != 1:
            raise ValueError("Expected one image and one detections tensor")
        tensor = tensors[0].type.tensor_type
        if tensor.elem_type != TensorProto.FLOAT or [d.dim_value for d in tensor.shape.dim] != dims:
            raise ValueError(f"Expected FP32 {dims}")
    nodes = {n.name: n for n in graph.node}
    if len(nodes) != len(graph.node):
        raise ValueError("Expected unique node names")
    weights = {w.name: w for w in graph.initializer}

    def find(name, kind):
        n = nodes.get(name)
        if (
            n is None
            or n.domain
            or n.op_type != kind
            or len(n.output) != 1
            or (kind != "Conv" and n.attribute)
        ):
            raise ValueError(f"Unsupported {kind} at {name}")
        return n

    replacements, packed_weights = {}, []
    deleted, internal, old_weights = set(), set(), set()
    for layer in (6, 13, 19):
        current = f"/model.{layer}/m.0/cv1/act/Mul_output_0"
        (producer,) = [n for n in graph.node if current in n.output]
        if (producer.domain, producer.op_type) not in (("", "Mul"), (DOMAIN, "YoloDual")):
            raise ValueError(f"Unknown input producer at {layer}")
        for block in (0, 1):
            root = f"/model.{layer}/m.0/m/m.{block}/"
            skip = current
            for stage in (1, 2):
                prefix = root + f"cv{stage}/"
                conv = find(prefix + "conv/Conv", "Conv")
                sig = find(prefix + "act/Sigmoid", "Sigmoid")
                mul = find(prefix + "act/Mul", "Mul")
                attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
                if (
                    len(conv.input) != 3
                    or conv.input[0] != current
                    or list(sig.input) != list(conv.output)
                    or list(mul.input) != [conv.output[0], sig.output[0]]
                    or attrs
                    != {
                        "group": 1,
                        "kernel_shape": [3, 3],
                        "pads": [1, 1, 1, 1],
                        "strides": [1, 1],
                        "dilations": [1, 1],
                    }
                ):
                    raise ValueError(f"Expected a 3x3 Conv + SiLU at {prefix}")
                if any(name not in weights or name == graph.input[0].name for name in conv.input[1:]):
                    raise ValueError(f"Expected fixed coefficients at {prefix}")
                packed = coefficients(*(numpy_helper.to_array(weights[name]) for name in conv.input[1:]))
                coeff_name = prefix + "coefficients"
                if coeff_name in weights:
                    raise ValueError(f"Existing packed coefficients at {prefix}")
                packed_weights.append(numpy_helper.from_array(packed, coeff_name))
                old_weights.update(conv.input[1:])
                inputs = [current, coeff_name]
                current = mul.output[0]
                internal.update((conv.output[0], sig.output[0]))
                deleted.update((sig.name, mul.name))
                if stage == 2:
                    add = find(root + "Add", "Add")
                    if list(add.input) != [skip, current]:
                        raise ValueError(f"Unexpected residual at {root}")
                    inputs.append(skip)
                    internal.add(current)
                    deleted.add(add.name)
                    current = add.output[0]
                replacements[conv.name] = helper.make_node(
                    "YoloWidePacked", inputs, [current], name=prefix + "Wide", domain=DOMAIN
                )

    seq = [replacements.get(n.name, n) for n in graph.node if n.name not in deleted]
    used = {x for n in seq for x in n.input} | {v.name for v in graph.output}
    if used & internal:
        raise ValueError("A fused intermediate has other consumers")
    del graph.node[:]
    graph.node.extend(seq)
    for name in old_weights - used:
        graph.initializer.remove(weights[name])
    graph.initializer.extend(packed_weights)
    for info in list(graph.value_info):
        if info.name in internal or info.name in old_weights - used:
            graph.value_info.remove(info)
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
