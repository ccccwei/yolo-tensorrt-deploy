"""Fuse YOLO26m classification depthwise Conv + SiLU in the three detection scales."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def rewrite(model):
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    weights = {t.name: t for t in graph.initializer}
    deleted = set()
    replacements = {}
    for level in range(3):
        for index in range(2):
            prefix = f"/model.23/one2one_cv3.{level}/one2one_cv3.{level}.{index}/one2one_cv3.{level}.{index}.0/"
            conv, sig, mul = [nodes[prefix + suffix] for suffix in ("conv/Conv", "act/Sigmoid", "act/Mul")]
            w, b = [numpy_helper.to_array(weights[name]) for name in conv.input[1:]]
            c = len(b)
            attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
            if (conv.op_type != "Conv" or sig.op_type != "Sigmoid" or mul.op_type != "Mul"
                    or w.shape != (c, 1, 3, 3) or c not in (256, 512)
                    or attrs != {"group": c, "kernel_shape": [3,3], "pads": [1,1,1,1],
                                 "strides": [1,1], "dilations": [1,1]}
                    or list(sig.input) != list(conv.output) or list(mul.input) != [conv.output[0], sig.output[0]]):
                raise ValueError(f"Unsupported layer at {prefix}")
            packed = np.vstack([w.reshape(c, 9).T, b[None, :]])
            rounded = packed.astype(np.float16)
            farther = np.nextafter(rounded, np.copysign(np.float16(np.inf), rounded))
            midpoint = (rounded.astype(np.float32) + farther.astype(np.float32)) * 0.5
            packed = np.where(packed == midpoint, farther.astype(np.float32), packed)
            packed_name = prefix + "coefficients"
            graph.initializer.append(numpy_helper.from_array(packed, packed_name))
            replacements[conv.name] = helper.make_node("YoloDwSilu", [conv.input[0], packed_name], list(mul.output),
                                                        name=prefix+"DwSilu", domain="yolo.deploy")
            deleted.update([sig.name, mul.name])
    seq = [replacements.get(n.name, n) for n in graph.node if n.name not in deleted]
    del graph.node[:]
    graph.node.extend(seq)
    used = {x for n in graph.node for x in n.input} | {v.name for v in graph.output}
    for w in weights.values():
        if w.name not in used:
            graph.initializer.remove(w)
    if not any(o.domain == "yolo.deploy" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("yolo.deploy", 1))
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    model = rewrite(onnx.load(args.source))
    with args.candidate.open("xb") as out:
        out.write(model.SerializeToString())
