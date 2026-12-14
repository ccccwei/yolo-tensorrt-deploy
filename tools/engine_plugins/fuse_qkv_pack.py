"""Fuse the two fixed YOLO26m attention input layouts for the FP16 TensorRT plugin."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PREFIXES = ("/model.10/m/m.0/attn/", "/model.22/m.0/m.0.1/attn/")
DOMAIN = "yolo.deploy"
PLUGIN = "YoloQkvPackHWC8"


def rewrite(model):
    onnx.checker.check_model(model, full_check=True)
    if [(op.domain, op.version) for op in model.opset_import] != [("", 16)]:
        raise ValueError("Expected a standard opset 16 model")
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    if len(nodes) != len(graph.node):
        raise ValueError("Expected unique node names")
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {v.name: (v.type.tensor_type.elem_type, [d.dim_value for d in v.type.tensor_type.shape.dim])
              for v in inferred.graph.value_info}
    constants = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in graph.node
                 if n.op_type == "Constant" and len(n.attribute) == 1 and n.attribute[0].name == "value"}
    insert_after = {}
    removed = set()
    for prefix in PREFIXES:
        def require(op, suffix, inputs, attributes):
            node = nodes.get(prefix + suffix)
            if (node is None or node.domain or node.op_type != op or list(node.input) != inputs
                    or {a.name: helper.get_attribute_value(a) for a in node.attribute} != attributes):
                raise ValueError(f"Unexpected wiring or attributes at {prefix}{suffix}")
            return node

        def constant(suffix, expected):
            name = nodes[prefix + suffix].output[0]
            if not np.array_equal(constants.get(name), expected):
                raise ValueError(f"Unexpected value at {prefix}{suffix}")
            return name

        conv = nodes[prefix + "qkv/conv/Conv"]
        source = conv.output[0]
        if conv.op_type != "Conv" or shapes.get(source) != (TensorProto.FLOAT, [1, 512, 20, 20]):
            raise ValueError(f"Expected static 4-head QKV projection at {prefix}")
        shape = constant("Constant", [1, 4, 128, 400])
        view = require("Reshape", "Reshape", [source, shape], {"allowzero": 0})
        sizes = nodes[prefix + "Split"].input[1]
        if not np.array_equal(constants.get(sizes), [32, 32, 64]):
            raise ValueError(f"Unexpected QKV partition at {prefix}")
        split = require("Split", "Split", [view.output[0], sizes], {"axis": 2})
        q, k, v = split.output
        scale = constant("Constant_1", np.float32(1 / np.sqrt(32)))
        scaled = require("Mul", "Mul", [q, scale], {})
        spatial_shape = constant("Constant_3", [1, 256, 20, 20])
        spatial = require("Reshape", "Reshape_2", [v, spatial_shape], {"allowzero": 0})
        removed.update(prefix + s for s in ("Constant", "Reshape", "Split", "Constant_1",
                                             "Mul", "Constant_3", "Reshape_2"))
        insert_after[conv.name] = helper.make_node(
            PLUGIN, [source], [scaled.output[0], k, v, spatial.output[0]], name=prefix + "pack", domain=DOMAIN)

    # Only these four outputs per projection survive the rewrite. Refuse extra users of
    # internal values, including exposed graph outputs and shared shape constants.
    dropped = {x for name in removed for x in nodes[name].output}
    dropped.difference_update(x for plugin in insert_after.values() for x in plugin.output)
    retained = []
    for node in graph.node:
        if node.name in removed:
            continue
        if dropped.intersection(node.input):
            raise ValueError(f"Intermediate still consumed by {node.name}")
        retained.append(node)
        if node.name in insert_after:
            retained.append(insert_after[node.name])
    if any(v.name in dropped for v in graph.output):
        raise ValueError("An intermediate is also a graph output")
    del graph.node[:]
    graph.node.extend(retained)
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
