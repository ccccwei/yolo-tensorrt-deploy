"""Let YOLO26m C3k projections read the complete C3k2 bypass after Split/Concat folding.

A zero prefix on the input-channel axis changes each finite-input projection
from W @ B to [0, W] @ [A, B]. TensorRT can then use the Concat allocation
for both readers. Recheck FP16 outputs after building, since tactics may change.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


DEFAULT_LAYERS = (2, 4, 16)
C3K_LAYERS = (2, 4, 6, 8, 13, 16, 19)
POINTWISE = {"dilations": [1, 1], "group": 1, "kernel_shape": [1, 1],
             "pads": [0, 0, 0, 0], "strides": [1, 1]}


def widen(model, layers=DEFAULT_LAYERS):
    """Check all targeted blocks before modifying any node or initializer."""
    onnx.checker.check_model(model)
    if not layers or len(set(layers)) != len(layers) or not set(layers).issubset(C3K_LAYERS):
        raise ValueError(f"Expected distinct C3k layer indices from {C3K_LAYERS}")
    if not any(op.domain == "" and op.version == 16 for op in model.opset_import):
        raise ValueError("Expected the YOLO26m opset 16 export")

    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    if len(nodes) != len(graph.node):
        raise ValueError("Expected unique node names")
    weights = {w.name: w for w in graph.initializer}
    constants = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in graph.node
                 if not n.domain and n.op_type == "Constant" and len(n.attribute) == 1
                 and n.attribute[0].name == "value"}
    uses = Counter(x for n in graph.node for x in n.input)
    uses.update(v.name for v in graph.output)
    inputs = {v.name for v in graph.input}

    def require(name, op, attributes, arity):
        node = nodes.get(name)
        if (node is None or node.domain or node.op_type != op or len(node.input) != arity
                or {a.name: helper.get_attribute_value(a) for a in node.attribute} != attributes):
            raise ValueError(f"Unexpected {op} at {name}")
        return node

    splits = []
    projections = []
    for index in layers:
        prefix = f"/model.{index}/"
        split = require(prefix + "Split", "Split", {"axis": 1}, 2)
        concat = require(prefix + "Concat", "Concat", {"axis": 1}, 2)
        outer = require(prefix + "cv1/conv/Conv", "Conv", POINTWISE, 3)
        sigmoid = require(prefix + "cv1/act/Sigmoid", "Sigmoid", {}, 1)
        mul = require(prefix + "cv1/act/Mul", "Mul", {}, 2)
        source, partitions = split.input
        if (list(sigmoid.input) != list(outer.output) or list(mul.input) != [outer.output[0], sigmoid.output[0]]
                or source != mul.output[0] or concat.input[0] != source):
            raise ValueError(f"Expected folded Split/Concat and the original SiLU at {prefix}")
        if len(split.output) != 2 or uses[split.output[0]] or uses[split.output[1]] != 2:
            raise ValueError(f"Expected only two consumers of the second half at {prefix}")
        outer_weight = weights.get(outer.input[1])
        if outer_weight is None or len(outer_weight.dims) != 4:
            raise ValueError(f"Expected fixed OIHW weights at {outer.name}")
        channels = outer_weight.dims[0] // 2
        if (channels == 0 or outer_weight.dims[0] != 2 * channels
                or not np.array_equal(constants.get(partitions), [channels, channels])):
            raise ValueError(f"Expected equal halves at {split.name}")
        for branch in ("cv1", "cv2"):
            conv = require(prefix + f"m.0/{branch}/conv/Conv", "Conv", POINTWISE, 3)
            data, key, _ = conv.input
            weight = weights.get(key)
            if (data != split.output[1] or weight is None or key in inputs or uses[key] != 1
                    or weight.data_type != TensorProto.FLOAT or list(weight.dims) != [channels // 2, channels, 1, 1]):
                raise ValueError(f"Expected an unshared FP32 projection of the second half at {conv.name}")
            projections.append((conv, weight, source))
        splits.append(split)

    for conv, weight, source in projections:
        values = numpy_helper.to_array(weight)
        widened = np.concatenate((np.zeros_like(values), values), axis=1)
        weight.CopyFrom(numpy_helper.from_array(widened, weight.name))
        conv.input[0] = source
    for split in splits:
        graph.node.remove(split)
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", choices=C3K_LAYERS, default=DEFAULT_LAYERS,
                        help="C3k2 block indices to widen (default: 2 4 16)")
    args = parser.parse_args()
    payload = widen(onnx.load(args.source), args.layers).SerializeToString()
    with args.candidate.open("xb") as output:
        output.write(payload)
