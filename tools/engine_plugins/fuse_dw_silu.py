"""Fuse the six YOLO26m classification depthwise Conv + SiLU pairs for TensorRT 8.6."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

if __package__:
    from .plugin_shapes import DOMAIN, infer_shapes
else:
    from plugin_shapes import DOMAIN, infer_shapes


def coefficients(weights, bias):
    """Store each 3x3 tap and then bias in consecutive channel order."""
    packed = np.vstack([weights.reshape(len(bias), 9).T, bias[None, :]])
    if packed.dtype != np.float32 or not np.isfinite(packed).all() or np.max(np.abs(packed)) > 65504:
        raise ValueError("Expected finite FP16-representable FP32 coefficients")
    # The TRT 8.6 depthwise tactic and the plugin constant path round FP16
    # midpoints differently. Preserve the observed convolution value at ties.
    rounded = packed.astype(np.float16)
    with np.errstate(over="ignore"):
        farther = np.nextafter(rounded, np.copysign(np.float16(np.inf), rounded))
    midpoint = (rounded.astype(np.float32) + farther.astype(np.float32)) * 0.5
    return np.where(packed == midpoint, farther.astype(np.float32), packed)


def rewrite(model):
    onnx.checker.check_model(model)
    opsets = {item.domain: item.version for item in model.opset_import}
    if opsets.get("") != 16 or opsets.get(DOMAIN, 1) != 1:
        raise ValueError("Expected an opset 16 YOLO26m export")
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    if len(nodes) != len(graph.node):
        raise ValueError("Expected unique ONNX node names")
    shapes = infer_shapes(model)
    weights = {t.name: t for t in graph.initializer}
    deleted, replaced_weights, internal = set(), set(), set()
    replacements, packed_weights = {}, []
    for level, side in enumerate((80, 40, 20)):
        for index in range(2):
            channels = 512 if level > 0 and index == 0 else 256
            prefix = f"/model.23/one2one_cv3.{level}/one2one_cv3.{level}.{index}/one2one_cv3.{level}.{index}.0/"
            conv, sig, mul = [nodes[prefix + suffix] for suffix in ("conv/Conv", "act/Sigmoid", "act/Mul")]
            attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
            if (any(n.domain or len(n.output) != 1 for n in (conv, sig, mul))
                    or conv.op_type != "Conv" or sig.op_type != "Sigmoid" or mul.op_type != "Mul"
                    or len(conv.input) != 3 or list(sig.input) != list(conv.output)
                    or list(mul.input) != [conv.output[0], sig.output[0]]
                    or shapes.get(conv.input[0]) != (TensorProto.FLOAT, [1, channels, side, side])
                    or attrs != {"group": channels, "kernel_shape": [3, 3], "pads": [1, 1, 1, 1],
                                 "strides": [1, 1], "dilations": [1, 1]}):
                raise ValueError(f"Unsupported layer at {prefix}")
            weight, bias = [numpy_helper.to_array(weights[name]) for name in conv.input[1:]]
            if weight.shape != (channels, 1, 3, 3) or bias.shape != (channels,):
                raise ValueError(f"Unexpected coefficient shape at {prefix}")
            packed_name = prefix + "coefficients"
            packed_weights.append(numpy_helper.from_array(coefficients(weight, bias), packed_name))
            replacements[conv.name] = helper.make_node(
                "YoloDwSilu", [conv.input[0], packed_name], list(mul.output), name=prefix + "DwSilu", domain=DOMAIN)
            deleted.update([sig.name, mul.name])
            internal.update([conv.output[0], sig.output[0]])
            replaced_weights.update(conv.input[1:])
    seq = [replacements.get(n.name, n) for n in graph.node if n.name not in deleted]
    used = {x for n in seq for x in n.input} | {v.name for v in graph.output}
    if used.intersection(internal):
        raise ValueError("A depthwise intermediate has additional consumers")
    if replaced_weights.intersection(v.name for v in graph.input):
        raise ValueError("Overridable convolution coefficients are unsupported")
    del graph.node[:]
    graph.node.extend(seq)
    for name in replaced_weights - used:
        graph.initializer.remove(weights[name])
    graph.initializer.extend(packed_weights)
    if DOMAIN not in opsets:
        model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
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
