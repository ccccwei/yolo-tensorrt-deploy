"""Fuse the two YOLO26m attention position encodings and bypass copies."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

if __package__:
    from .fuse_dw_silu import coefficients
else:
    from fuse_dw_silu import coefficients

DOMAIN = "yolo.deploy"
BLOCKS = {10: "m/m.0/", 22: "m.0/m.0.1/"}


def rewrite(model, pe=True, bypass=True):
    onnx.checker.check_model(model)
    if {o.domain: o.version for o in model.opset_import} != {"": 16, DOMAIN: 1}:
        raise ValueError("Expected YOLO26m opset 16 with yolo.deploy v1")
    g = model.graph
    if len(g.input) != 1 or len(g.output) != 1:
        raise ValueError("Expected a static single-input/output graph")
    for tensor, shape in [(g.input[0], [1, 3, 640, 640]), (g.output[0], [1, 300, 6])]:
        if (
            tensor.type.tensor_type.elem_type != onnx.TensorProto.FLOAT
            or [d.dim_value for d in tensor.type.tensor_type.shape.dim] != shape
        ):
            raise ValueError(f"Unexpected boundary at {tensor.name}")
    nodes = {n.name: n for n in g.node}
    weights = {t.name: t for t in g.initializer}
    if len(nodes) != len(g.node) or not (pe or bypass):
        raise ValueError("Expected unique nodes and at least one transformation")
    replacements, deleted, internal, old = {}, set(), set(), set()
    added = []

    def attrs(n):
        return {a.name: helper.get_attribute_value(a) for a in n.attribute}

    for block, suffix in BLOCKS.items():
        base = f"/model.{block}/"
        root = base + suffix
        prefix = root + "attn/"
        if pe:
            pack = nodes[prefix + "pack"]
            conv = nodes[prefix + "pe/conv/Conv"]
            add = nodes[prefix + "Add"]
            residual = nodes[prefix + "Reshape_1"]
            shape = nodes[prefix + "Constant_2"]
            required = {
                "group": 256,
                "kernel_shape": [3, 3],
                "pads": [1, 1, 1, 1],
                "strides": [1, 1],
                "dilations": [1, 1],
            }
            if (
                pack.domain != DOMAIN
                or pack.op_type != "YoloQkvPackHWC8"
                or len(pack.output) != 4
                or conv.domain
                or conv.op_type != "Conv"
                or attrs(conv) != required
                or len(conv.input) != 3
                or len(conv.output) != 1
                or conv.input[0] != pack.output[3]
                or add.domain
                or add.op_type != "Add"
                or list(add.input) != [residual.output[0], conv.output[0]]
                or len(add.output) != 1
                or residual.domain
                or residual.op_type != "Reshape"
                or list(residual.input) != [nodes[prefix + "MatMul_1"].output[0], shape.output[0]]
                or shape.domain
                or shape.op_type != "Constant"
                or not np.array_equal(numpy_helper.to_array(attrs(shape)["value"]), [1, 256, 20, 20])
            ):
                raise ValueError(f"Unexpected PE graph at {prefix}")
            w, b = [numpy_helper.to_array(weights[v]) for v in conv.input[1:]]
            coeff = prefix + "pe_coefficients"
            if w.shape != (256, 1, 3, 3) or b.shape != (256,) or coeff in weights:
                raise ValueError(f"Unexpected PE weights at {prefix}")
            added.append(numpy_helper.from_array(coefficients(w, b), coeff))
            replacements[add.name] = helper.make_node(
                "YoloPeAdd20",
                [conv.input[0], coeff, residual.output[0]],
                list(add.output),
                name=prefix + "PeAdd",
                domain=DOMAIN,
            )
            old.update(conv.input[1:])
            deleted.add(conv.name)
            internal.update(conv.output)
        if bypass:
            split = nodes[base + "Split"]
            concat = nodes[base + "Concat"]
            (sizes,) = [n for n in g.node if split.input[1] in n.output]
            source = nodes[base + "cv1/act/Mul"].output[0]
            end = nodes[root + "Add_1"].output[0]
            if (
                split.domain
                or split.op_type != "Split"
                or attrs(split) != {"axis": 1}
                or len(split.output) != 2
                or split.input[0] != source
                or sizes.domain
                or sizes.op_type != "Constant"
                or not np.array_equal(numpy_helper.to_array(attrs(sizes)["value"]), [256, 256])
                or concat.domain
                or concat.op_type != "Concat"
                or attrs(concat) != {"axis": 1}
                or list(concat.input) != [split.output[0] if block == 10 else source, end]
            ):
                raise ValueError(f"Unexpected bypass graph at {base}")
            # model.10 rejoins the first 256 channels. model.22 rejoins
            # the full widened input. Neither needs a separate first slice.
            replacements[split.name] = helper.make_node(
                "YoloAttentionSlice", [source], [split.output[1]], name=base + "AttentionSlice", domain=DOMAIN
            )
            replacements[concat.name] = helper.make_node(
                "YoloAttentionJoin512" if block == 10 else "YoloAttentionJoin768",
                [source, end],
                list(concat.output),
                name=base + "AttentionJoin",
                domain=DOMAIN,
            )
            internal.add(split.output[0])
            if all(
                n.name in ("/model.10/Split", "/model.22/Split") or sizes.output[0] not in n.input
                for n in g.node
            ):
                deleted.add(sizes.name)
                internal.update(sizes.output)

    seq = [replacements.get(n.name, n) for n in g.node if n.name not in deleted]
    used = {x for n in seq for x in n.input} | {v.name for v in g.output}
    if internal.intersection(used) or old.intersection(v.name for v in g.input):
        raise ValueError("Unexpected external users or overridable coefficients")
    del g.node[:]
    g.node.extend(seq)
    for name in old - used:
        g.initializer.remove(weights[name])
    g.initializer.extend(added)
    for v in list(g.value_info):
        if v.name in internal or v.name in old - used:
            g.value_info.remove(v)
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--only", choices=["pe", "bypass"])
    a = parser.parse_args()
    payload = rewrite(onnx.load(a.source), a.only != "bypass", a.only != "pe").SerializeToString()
    with a.destination.open("xb") as out:
        out.write(payload)
