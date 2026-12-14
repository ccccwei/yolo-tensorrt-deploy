"""Fuse the model.2 exit and optionally optimize other projections on the multiscale graph."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

if __package__:
    from . import fuse_attention, fuse_wide
    from .check_projections import extract_chain
    from .plugin_shapes import DOMAIN
else:
    import fuse_attention
    import fuse_wide
    from check_projections import extract_chain
    from plugin_shapes import DOMAIN

INNER = "/model.2/m.0/cv3/Projection"
OUTER = "/model.2/cv2/Projection"
EXIT = "/model.2/Exit160"
HEAD = tuple(f"/model.23/one2one_cv3.0/one2one_cv3.0.{i}/one2one_cv3.0.{i}.1/" for i in (0, 1))


def exit_inputs(graph):
    nodes = {n.name: n for n in graph.node}
    a, b = nodes[INNER], nodes[OUTER]
    tensors = {w.name: w for w in graph.initializer}
    if len(nodes) != len(graph.node) or EXIT in nodes:
        raise ValueError("Unexpected node names")
    for n, count in ((a, 4160), (b, 49408)):
        if (
            n.op_type != "YoloProjection"
            or n.domain != DOMAIN
            or n.attribute
            or len(n.input) != 3
            or len(n.output) != 1
        ):
            raise ValueError(f"Expected split projection at {n.name}")
        coeff = tensors[n.input[1]]
        if coeff.data_type != TensorProto.FLOAT or list(coeff.dims) != [count]:
            raise ValueError(f"Unexpected coefficients at {n.name}")
    front = nodes["/model.2/Front"]
    last = nodes["/model.2/m.0/m/m.1/cv2/Narrow"]
    if (
        front.op_type != "YoloFront"
        or front.domain != DOMAIN
        or last.op_type != "YoloNarrow"
        or last.domain != DOMAIN
        or a.input[0] != last.output[0]
        or a.input[2] != front.output[2]
        or b.input[0] != front.output[0]
        or b.input[2] != a.output[0]
        or any(a.output[0] in n.input for n in graph.node if n.name != OUTER)
        or any(a.output[0] == t.name for t in graph.output)
    ):
        raise ValueError("Unexpected model.2 routing or additional feature consumers")
    return [b.input[0], a.input[0], a.input[2], a.input[1], b.input[1]]


def replace_exits(model, head):
    onnx.checker.check_model(model)
    g = model.graph
    if {op.domain: op.version for op in model.opset_import} != {"": 16, DOMAIN: 1}:
        raise ValueError("Expected the multiscale graph with yolo.deploy v1")
    inputs = exit_inputs(g)
    nodes = {n.name: n for n in g.node}
    removed, internal, weights = {INNER}, {nodes[INNER].output[0]}, set()
    replacements = {
        OUTER: helper.make_node("YoloExit160", inputs, list(nodes[OUTER].output), name=EXIT, domain=DOMAIN)
    }
    for prefix in HEAD if head else ():
        tiny, coeff = extract_chain(model, (prefix, 80, 256, 256, 1, 1), rounding="away", interleave=True)
        conv, sig, mul = tiny.graph.node
        if (
            conv.input[0] != prefix[:-2] + "0/act/Mul_output_0"
            or sig.attribute
            or mul.attribute
            or any(len(n.output) != 1 for n in (conv, sig, mul))
        ):
            raise ValueError(f"Unexpected detection branch at {prefix}")
        name = prefix + "projection_coefficients"
        if any(w.name == name for w in g.initializer):
            raise ValueError(f"Name collision at {prefix}")
        g.initializer.append(numpy_helper.from_array(coeff.astype(np.float32), name))
        removed.update([sig.name, mul.name])
        internal.update([conv.output[0], sig.output[0]])
        weights.update(conv.input[1:])
        replacements[conv.name] = helper.make_node(
            "YoloProjection",
            [conv.input[0], name],
            list(mul.output),
            name=prefix + "Projection",
            domain=DOMAIN,
        )
    seq = [replacements.get(n.name, n) for n in g.node if n.name not in removed]
    used = {name for n in seq for name in n.input} | {v.name for v in g.output}
    if internal & used or weights & {v.name for v in g.input}:
        raise ValueError("Unexpected graph users or overridable coefficients")
    del g.node[:]
    g.node.extend(seq)
    for w in list(g.initializer):
        if w.name in weights - used:
            g.initializer.remove(w)
    for v in list(g.value_info):
        if v.name in internal or v.name in weights - used:
            g.value_info.remove(v)
    onnx.checker.check_model(model)
    return model


def rewrite(model, stage):
    if stage == "exits":
        return replace_exits(model, False)
    model = fuse_attention.rewrite(fuse_wide.rewrite(model))
    if stage == "separate":
        return model
    return replace_exits(model, stage == "final")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("exits", "separate", "joined", "final"), default="final")
    args = parser.parse_args()
    data = rewrite(onnx.load(args.source), args.stage).SerializeToString()
    with args.output.open("xb") as f:
        f.write(data)
