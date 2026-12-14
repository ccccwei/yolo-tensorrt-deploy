"""Evaluate YOLO26m class sigmoid on anchor maxima and selected logits."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def rewrite(model):
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    produced = {output: n for n in graph.node for output in n.output}
    graph_outputs = {output.name for output in graph.output}

    def get(name, op, attrs):
        node = nodes["/model.23/" + name]
        if (node.domain or node.op_type != op
                or {a.name: helper.get_attribute_value(a) for a in node.attribute} != attrs):
            raise ValueError(f"Unexpected operation or attributes at {node.name}")
        return node

    def consumers(value):
        if value in graph_outputs:
            raise ValueError(f"Would change graph output {value}")
        return Counter(n.name for n in graph.node for item in n.input if item == value)

    sig = get("Sigmoid", "Sigmoid", {})
    cat = get("Concat_3", "Concat", {"axis": 1})
    trans = get("Transpose", "Transpose", {"perm": [0, 2, 1]})
    split = get("Split", "Split", {"axis": -1})
    reduce = get("ReduceMax", "ReduceMax", {"axes": [-1], "keepdims": 0})
    gather = get("GatherElements", "GatherElements", {"axis": 1})
    if (len(cat.input) != 2 or cat.input[1] != sig.output[0]
            or list(trans.input) != list(cat.output) or split.input[0] != trans.output[0]
            or len(split.input) != 2 or len(split.output) != 2
            or reduce.input[0] != split.output[1] or gather.input[0] != split.output[1]):
        raise ValueError("Unexpected class and box head wiring")
    sizes = produced[split.input[1]]
    if (sizes.op_type != "Constant" or sizes.domain or len(sizes.attribute) != 1
            or sizes.attribute[0].name != "value"
            or not np.array_equal(numpy_helper.to_array(sizes.attribute[0].t), [4, 80])):
        raise ValueError("Expected [4, 80] box and class split widths")
    for value, expected in (
        (sig.output[0], [cat.name]), (cat.output[0], [trans.name]),
        (trans.output[0], [split.name]), (split.output[1], [reduce.name, gather.name])
    ):
        if consumers(value) != Counter(expected):
            raise ValueError(f"Unexpected consumers of {value}")
    boxes, logits = cat.input[0], sig.input[0]
    inferred = onnx.shape_inference.infer_shapes(model, data_prop=True)
    shapes = {v.name: (v.type.tensor_type.elem_type, [d.dim_value for d in v.type.tensor_type.shape.dim])
              for v in inferred.graph.value_info}
    # ONNX leaves the batch of the box Slice symbolic. The original Concat requires
    # the same batch as logits and Split fixes the channel count.
    if (shapes.get(boxes) not in [(TensorProto.FLOAT, [0, 4, 8400]), (TensorProto.FLOAT, [1, 4, 8400])]
            or shapes.get(logits) != (TensorProto.FLOAT, [1, 80, 8400])):
        raise ValueError("Expected YOLO26m box and class logits at 8400 anchors")

    def value(suffix):
        return "/deferred_head_sigmoid/" + suffix

    fresh = [value(s) for s in ("transposed_logits", "anchor_max", "gathered_logits")]
    if any(v in produced for v in fresh):
        raise ValueError("Candidate tensor name already exists")
    trans_logits, anchor_max, selected = fresh
    replace = {
        sig.name: [], cat.name: [], trans.name: [],
        split.name: [
            helper.make_node("Transpose", [boxes], [split.output[0]], name=value("boxes"), perm=[0, 2, 1]),
            helper.make_node("Transpose", [logits], [trans_logits], name=value("scores"), perm=[0, 2, 1]),
        ],
        reduce.name: [
            helper.make_node("ReduceMax", [logits], [anchor_max], name=value("reduce"), axes=[1], keepdims=0),
            helper.make_node("Sigmoid", [anchor_max], list(reduce.output), name=value("max_sigmoid")),
        ],
        gather.name: [
            helper.make_node("GatherElements", [trans_logits, gather.input[1]], [selected],
                             name=value("gather"), axis=1),
            helper.make_node("Sigmoid", [selected], list(gather.output), name=value("selected_sigmoid")),
        ],
    }
    if consumers(sizes.output[0]) == Counter([split.name]):
        replace[sizes.name] = []
    result = [out for node in graph.node for out in replace.get(node.name, [node])]
    del graph.node[:]
    graph.node.extend(result)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = rewrite(onnx.load(args.source)).SerializeToString()
    with args.candidate.open("xb") as output:
        output.write(result)
