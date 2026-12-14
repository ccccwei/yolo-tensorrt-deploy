"""Fuse YOLO26m's stride-one SPPF pool cascade and channel concatenation."""
import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper

if __package__:
    from .plugin_shapes import DOMAIN, infer_shapes
else:
    from plugin_shapes import DOMAIN, infer_shapes


def rewrite(model):
    onnx.checker.check_model(model)
    opsets = {op.domain: op.version for op in model.opset_import}
    if opsets.get("") != 16 or opsets.get(DOMAIN, 1) != 1:
        raise ValueError("Expected an opset 16 YOLO26m export")
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    if len(nodes) != len(graph.node):
        raise ValueError("Expected unique node names")
    pools = [nodes[f"/model.9/{s}/MaxPool"] for s in ("m", "m_1", "m_2")]
    concat = nodes["/model.9/Concat"]
    projection = nodes["/model.9/cv1/conv/Conv"]
    source = projection.output[0]
    if (projection.domain or projection.op_type != "Conv"
            or infer_shapes(model).get(source) != (TensorProto.FLOAT, [1, 256, 20, 20])):
        raise ValueError("Expected a static [1,256,20,20] SPPF projection")
    fields = {"ceil_mode": 0, "dilations": [1, 1], "kernel_shape": [5, 5],
              "pads": [2, 2, 2, 2], "strides": [1, 1]}
    values = [source]
    for n in pools:
        if (n.domain or n.op_type != "MaxPool" or list(n.input) != [values[-1]]
                or len(n.output) != 1 or {a.name: helper.get_attribute_value(a) for a in n.attribute} != fields):
            raise ValueError(f"Unexpected SPPF pool at {n.name}")
        values.append(n.output[0])
    if (concat.domain or concat.op_type != "Concat" or list(concat.input) != values
            or {a.name: helper.get_attribute_value(a) for a in concat.attribute} != {"axis": 1}):
        raise ValueError("Expected four ordered SPPF tensors")
    removed = {n.name for n in pools}
    dropped = set(values[1:])
    if (any(dropped.intersection(n.input) for n in graph.node if n.name not in removed and n.name != concat.name)
            or any(v.name in dropped for v in graph.output)):
        raise ValueError("Pool output has other consumers")
    concat.CopyFrom(helper.make_node("YoloSppfHWC8", [source], list(concat.output),
                                     domain=DOMAIN, name="/model.9/SppfPoolConcat"))
    for pool in pools:
        graph.node.remove(pool)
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
    with args.candidate.open("xb") as f:
        f.write(payload)
