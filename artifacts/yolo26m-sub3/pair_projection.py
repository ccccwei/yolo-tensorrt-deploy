"""Replace YOLO26m's widened C3k projection pairs with YoloC3kPair plugins."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

CHANNELS = {2: 64, 4: 128, 6: 256, 8: 256, 13: 256, 16: 128, 19: 256}
CONV_ATTRS = {"dilations": [1, 1], "group": 1, "kernel_shape": [1, 1],
              "pads": [0, 0, 0, 0], "strides": [1, 1]}


def midpoint_count(arr):
    rounded = arr.astype(np.float16)
    neighbor = np.nextafter(rounded, np.where(arr > rounded, np.float16(np.inf), np.float16(-np.inf)))
    midpoint = (rounded.astype(np.float32) + neighbor.astype(np.float32)) * 0.5
    return int(np.count_nonzero(arr == midpoint))


def rewrite(model, layers):
    onnx.checker.check_model(model)
    if not layers or len(set(layers)) != len(layers) or not set(layers).issubset(CHANNELS):
        raise ValueError("Expected distinct C3k layer indices")
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    weights = {tensor.name: tensor for tensor in graph.initializer}
    uses = Counter(name for node in graph.node for name in node.input)
    uses.update(v.name for v in graph.output)
    inputs = {v.name for v in graph.input}
    if len(nodes) != len(graph.node):
        raise ValueError("Expected unique node names")

    def require(name, kind, arity, attrs):
        n = nodes.get(name)
        if (n is None or n.domain or n.op_type != kind or len(n.input) != arity or len(n.output) != 1
                or {a.name: helper.get_attribute_value(a) for a in n.attribute} != attrs):
            raise ValueError(f"Unexpected {kind} at {name}")
        return n

    removed, obsolete = set(), set()
    replacements, packed_weights = {}, []
    for layer in layers:
        channels = CHANNELS[layer]
        prefix = f"/model.{layer}/m.0/"
        source = nodes[f"/model.{layer}/cv1/act/Mul"].output[0]
        matrices, biases, outputs = [], [], []
        for branch in ("cv1", "cv2"):
            base = prefix + branch
            conv = require(base + "/conv/Conv", "Conv", 3, CONV_ATTRS)
            sigmoid = require(base + "/act/Sigmoid", "Sigmoid", 1, {})
            mul = require(base + "/act/Mul", "Mul", 2, {})
            if (conv.input[0] != source or sigmoid.input[0] != conv.output[0]
                    or list(mul.input) != [conv.output[0], sigmoid.output[0]]
                    or uses[conv.output[0]] != 2 or uses[sigmoid.output[0]] != 1):
                raise ValueError(f"Expected a private Conv + SiLU path from the full input at {base}")
            if any(name in inputs or uses[name] != 1 for name in conv.input[1:]):
                raise ValueError(f"Shared or overridable coefficients at {base}")
            w, b = [numpy_helper.to_array(weights[name]) for name in conv.input[1:]]
            if (w.dtype != np.float32 or b.dtype != np.float32 or not np.isfinite(w).all()
                    or not np.isfinite(b).all() or w.shape != (channels // 2, 2 * channels, 1, 1)
                    or b.shape != (channels // 2,) or np.any(w[:, :channels])):
                raise ValueError(f"Expected widened FP32 weights with a zero prefix at {base}")
            matrices.append(w[:, channels:, 0, 0])
            biases.append(b)
            outputs.append(mul.output[0])
            obsolete.update(conv.input[1:])
            removed.update([conv.name, sigmoid.name, mul.name])
        # Warp layout [out_group, k16, lane, 4]. The last row remains in output order.
        matrix = np.vstack(matrices)
        tiled = matrix.reshape(channels // 8, 8, channels // 16, 2, 4, 2)
        reordered = tiled.transpose(0, 2, 1, 4, 3, 5).reshape(channels, channels)
        packed = np.vstack([reordered, np.concatenate(biases)])
        name = prefix + "Pair"
        packed_name = name + "_coefficients"
        packed_weights.append(numpy_helper.from_array(packed, packed_name))
        replacements[prefix + "cv1/conv/Conv"] = helper.make_node(
            "YoloC3kPair", [source, packed_name], outputs, name=name, domain="yolo.deploy")
        print(f"{name} {packed.shape} FP16 midpoint count: W={midpoint_count(packed[:-1])}, "
              f"bias={midpoint_count(packed[-1])}")

    retained = [replacements.get(n.name, n) for n in graph.node
                if n.name not in removed or n.name in replacements]
    del graph.node[:]
    graph.node.extend(retained)
    for name in obsolete:
        graph.initializer.remove(weights[name])
    graph.initializer.extend(packed_weights)
    if not any(op.domain == "yolo.deploy" for op in model.opset_import):
        model.opset_import.append(helper.make_opsetid("yolo.deploy", 1))
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", choices=tuple(CHANNELS), default=tuple(CHANNELS))
    args = parser.parse_args()
    payload = rewrite(onnx.load(args.source), args.layers).SerializeToString()
    with args.candidate.open("xb") as output:
        output.write(payload)
