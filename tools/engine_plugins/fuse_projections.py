"""Replace selected Conv + SiLU sequences and their input joins in the YOLO26m narrow graph.

Layer numbers are 1-based kernel indices in the verified combined.engine.
The plugin expects an interleaved FP16 filter bank and bias in a single input.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

if __package__:
    from .check_projections import SHAPES, extract_chain, fp16
    from .plugin_shapes import DOMAIN, infer_shapes
else:
    from check_projections import SHAPES, extract_chain, fp16
    from plugin_shapes import DOMAIN, infer_shapes


def contracts(model):
    # Temporarily provide fixed plugin contracts to ONNX.
    hints = {"YoloNarrow": [1, 32, 160, 160], "YoloSppfHWC8": [1, 1024, 20, 20]}
    info = model.graph.value_info
    known = {v.name for v in info}
    start = len(info)
    try:
        for n in model.graph.node:
            if n.domain == DOMAIN and n.op_type in hints:
                if len(n.output) != 1:
                    raise ValueError(f"Invalid plugin at {n.name}")
                if n.output[0] not in known:
                    info.append(
                        helper.make_tensor_value_info(n.output[0], TensorProto.FLOAT, hints[n.op_type])
                    )
        return infer_shapes(model)
    finally:
        del info[start:]


def rewrite(
    model,
    layers,
    split13=False,
    inner=False,
    front=False,
    neck=False,
    tail=False,
    exit16=False,
    blocks=(),
    entry4=False,
    up40=False,
    join19=False,
    exits=(),
):
    onnx.checker.check_model(model)
    if (
        (not layers and not (tail or exit16))
        or len(set(layers)) != len(layers)
        or set(layers) - SHAPES.keys()
    ):
        raise ValueError("Select unique kernel numbers from K2, K13 and K25")
    if (
        set(blocks) - {4, 6, 13, 19}
        or set(exits) - {4, 6, 13, 19}
        or len(set(blocks)) != len(blocks)
        or len(set(exits)) != len(exits)
    ):
        raise ValueError("Expected unique block indices 4, 6, 13, or 19")
    if 4 in exits and 25 not in layers:
        raise ValueError("Block 4 exit requires K25")
    if split13 and 13 not in layers:
        raise ValueError("--split13 requires K13")
    if (inner or front) and not split13:
        raise ValueError("--inner and --front require --split13")
    if tail and not neck:
        raise ValueError("--tail requires --neck")
    if {o.domain: o.version for o in model.opset_import} != {"": 16, DOMAIN: 1}:
        raise ValueError("Expected YOLO26m opset 16 with yolo.deploy v1")
    g = model.graph
    for tensors, dims in [(g.input, [1, 3, 640, 640]), (g.output, [1, 300, 6])]:
        if len(tensors) != 1:
            raise ValueError("Expected one graph input and one output")
        t = tensors[0].type.tensor_type
        if t.elem_type != TensorProto.FLOAT or [d.dim_value for d in t.shape.dim] != dims:
            raise ValueError(f"Expected FP32 {dims}")
    nodes = {n.name: n for n in g.node}
    if len(nodes) != len(g.node):
        raise ValueError("Expected unique node names")
    shapes = contracts(model)
    weights = {w.name: w for w in g.initializer}
    replacements, added = {}, []
    removed, internal, old = set(), set(), set()

    def chain(spec):
        prefix, size, ci, co, width, stride = spec
        tiny, packed = extract_chain(model, spec, rounding="away", interleave=True)
        conv, sig, mul = tiny.graph.node
        if (
            sig.attribute
            or mul.attribute
            or any(len(n.output) != 1 for n in (conv, sig, mul))
            or shapes.get(conv.input[0]) != (TensorProto.FLOAT, [1, ci, size, size])
            or any(
                shapes.get(n.output[0]) != (TensorProto.FLOAT, [1, co, size // stride, size // stride])
                for n in (conv, sig, mul)
            )
        ):
            raise ValueError(f"Unexpected graph boundaries at {prefix}")
        if packed.shape != (width * width * co * ci + co,) or packed.dtype != np.float16:
            raise ValueError(f"Invalid coefficient array at {prefix}")
        removed.update([sig.name, mul.name])
        internal.update([conv.output[0], sig.output[0]])
        old.update(conv.input[1:])
        return conv, mul.output[0], packed

    def constant(prefix, packed):
        name = prefix + "projection_coefficients"
        if name in weights or name in shapes:
            raise ValueError(f"Coefficient name collision at {prefix}")
        # Exact FP16 values represented as FLOAT to match the surrounding ONNX graph.
        added.append(numpy_helper.from_array(packed.astype(np.float32), name))
        return name

    def split(key, conv, sources, channels, size):
        concat = nodes[key]
        if (
            concat.domain
            or concat.op_type != "Concat"
            or list(concat.output) != [conv.input[0]]
            or list(concat.input) != sources
            or {a.name: helper.get_attribute_value(a) for a in concat.attribute} != {"axis": 1}
            or any(
                shapes.get(x) != (TensorProto.FLOAT, [1, c, size, size])
                for x, c in zip(sources, channels, strict=True)
            )
        ):
            raise ValueError(f"Unexpected channel concat at {key}")
        removed.add(key)
        internal.add(conv.input[0])

    def projection(spec, branches=None):
        conv, output, packed = chain(spec)
        inputs = [conv.input[0], constant(spec[0], packed)]
        if branches is not None:
            key, sources, channels = branches
            split(key, conv, sources, channels, size=spec[1])
            inputs = [sources[0], inputs[1], sources[1]]
        replacements[conv.name] = helper.make_node(
            "YoloProjection", inputs, [output], name=spec[0] + "Projection", domain=DOMAIN
        )

    def fuse_inner(block, size, channels, last):
        root = block + "m.0/"
        x = nodes[block + "cv1/act/Mul"].output[0]
        half, arm = channels // 2, channels // 4
        arms = [chain((root + f"cv{stage}/", size, channels, arm, 1, 1)) for stage in (1, 2)]
        banks, biases = [], []
        for conv, _, _ in arms:
            bank, bias = (numpy_helper.to_array(weights[name]) for name in conv.input[1:])
            if conv.input[0] != x or np.any(bank[:, :half] != 0):
                raise ValueError("Dual projection must consume the same tensor with a zero first half")
            banks.append(bank[:, half:, 0, 0])
            biases.append(bias)
        # Concatenate output channels before permuting the pairs in each group of 32.
        order = np.arange(half).reshape(-1, 4, 4, 2).swapaxes(1, 2).ravel()
        packed = np.concatenate((np.concatenate(banks)[order].ravel(), np.concatenate(biases)[order]))
        coeff = constant(root + "Dual/", fp16(packed, "away"))
        outputs = [output for _, output, _ in arms]
        replacements[arms[0][0].name] = helper.make_node(
            "YoloDual", [x, coeff], outputs, name=root + "Dual", domain=DOMAIN
        )
        removed.add(arms[1][0].name)
        projection(
            (root + "cv3/", size, half, half, 1, 1),
            (root + "Concat", [last.output[0], outputs[1]], (arm, arm)),
        )

    def exit_branches(block, channels):
        sources = [nodes[block + p].output[0] for p in ("cv1/act/Mul", "m.0/cv3/act/Mul")]
        return block + "Concat", sources, (channels, channels // 2)

    for k in sorted(layers):
        branches = exit_branches("/model.2/", 128) if split13 and k == 13 else None
        if k == 25 and 4 in exits:
            branches = exit_branches("/model.4/", 256)
        projection(SHAPES[k], branches)
    if front:
        projection(("/model.2/cv1/", 160, 128, 128, 1, 1))
    if inner:
        last = nodes["/model.2/m.0/m/m.1/cv2/Narrow"]
        if last.domain != DOMAIN or last.op_type != "YoloNarrow":
            raise ValueError("Expected K9 from YoloNarrow")
        fuse_inner("/model.2/", 160, 128, last)

    def upsample(idx, coarse_id, skip_id, side, channels):
        resize_prefix = f"/model.{idx}/"
        resize, scale = nodes[resize_prefix + "Resize"], nodes[resize_prefix + "Constant"]
        coarse = nodes[f"/model.{coarse_id}/cv2/act/Mul"].output[0]
        skip = nodes[f"/model.{skip_id}/cv2/act/Mul"].output[0]
        attrs = {a.name: helper.get_attribute_value(a) for a in resize.attribute}
        if (
            scale.domain
            or scale.op_type != "Constant"
            or len(scale.output) != 1
            or len(scale.attribute) != 1
            or scale.attribute[0].name != "value"
            or scale.attribute[0].t.data_type != TensorProto.FLOAT
            or not np.array_equal(numpy_helper.to_array(scale.attribute[0].t), [1, 1, 2, 2])
        ):
            raise ValueError("Expected fixed 2x spatial scaling at " + resize_prefix)
        if (
            resize.domain
            or resize.op_type != "Resize"
            or len(resize.output) != 1
            or list(resize.input) != [coarse, "", scale.output[0]]
            or attrs.get("mode") != b"nearest"
            or attrs.get("nearest_mode") != b"floor"
            or attrs.get("coordinate_transformation_mode") != b"asymmetric"
            or set(attrs) - {"mode", "nearest_mode", "coordinate_transformation_mode", "cubic_coeff_a"}
            or shapes.get(coarse) != (TensorProto.FLOAT, [1, 512, side // 2, side // 2])
        ):
            raise ValueError("Expected nearest/asymmetric/floor at " + resize_prefix)
        prefix = f"/model.{idx + 2}/cv1/"
        conv, output, packed = chain((prefix, side, 1024, channels, 1, 1))
        split(f"/model.{idx + 1}/Concat", conv, [resize.output[0], skip], (512, 512), size=side)
        removed.add(resize.name)
        internal.add(resize.output[0])
        if all(scale.output[0] not in n.input for n in g.node if n.name != resize.name) and all(
            out.name != scale.output[0] for out in g.output
        ):
            removed.add(scale.name)
            internal.add(scale.output[0])
        replacements[conv.name] = helper.make_node(
            "YoloProjection",
            [coarse, constant(prefix, packed), skip],
            [output],
            name=prefix + "Projection",
            domain=DOMAIN,
        )

    if neck:
        upsample(14, 13, 4, 80, 256)
    if up40:
        upsample(11, 10, 6, 40, 512)
    if join19:
        inputs = [nodes[f"/model.{n}/act/Mul"].output[0] for n in ("17", "13/cv2")]
        projection(("/model.19/cv1/", 40, 768, 512, 1, 1), ("/model.18/Concat", inputs, (256, 512)))
    if entry4:
        projection(("/model.4/cv1/", 80, 256, 256, 1, 1))
    for idx in sorted(blocks):
        block = f"/model.{idx}/"
        last = nodes[block + "m.0/m/m.1/Add"]
        if last.domain or last.op_type != "Add":
            raise ValueError(f"Expected residual Add at {block}")
        fuse_inner(block, 80 if idx == 4 else 40, 256 if idx == 4 else 512, last)
    for idx in sorted(set(exits) - {4}):
        block = f"/model.{idx}/"
        projection((block + "cv2/", 40, 768, 512, 1, 1), exit_branches(block, 512))
    if tail:
        last = nodes["/model.16/m.0/m/m.1/Add"]
        if last.domain or last.op_type != "Add":
            raise ValueError("Expected residual Add at model.16")
        fuse_inner("/model.16/", 80, 256, last)
    if tail or exit16:
        projection(("/model.16/cv2/", 80, 384, 256, 1, 1), exit_branches("/model.16/", 256))
    seq = [replacements.get(n.name, n) for n in g.node if n.name not in removed]
    used = {x for n in seq for x in n.input} | {v.name for v in g.output}
    if used & internal:
        raise ValueError("A fused intermediate has other consumers")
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--layers",
        type=int,
        choices=SHAPES,
        nargs="+",
        default=[],
        help="Required unless testing --tail or --exit16",
    )
    p.add_argument("--split13", action="store_true")
    p.add_argument(
        "--inner", action="store_true", help="Combine both widened branches, bypass the inner Concat"
    )
    p.add_argument("--front", action="store_true", help="Also replace the 128-channel pointwise K3")
    p.add_argument(
        "--neck", action="store_true", help="Fuse model.14 Resize and model.15 Concat into model.16 cv1"
    )
    p.add_argument(
        "--tail", action="store_true", help="Fuse model.16 m.0 branches and both Concats (requires --neck)"
    )
    p.add_argument(
        "--exit16",
        action="store_true",
        help="Fuse only model.16 exit Concat and cv2, also included by --tail",
    )
    p.add_argument(
        "--blocks",
        nargs="+",
        type=int,
        choices=(4, 6, 13, 19),
        default=[],
        help="Replace both widened projections and the inner join",
    )
    p.add_argument(
        "--exits",
        nargs="+",
        type=int,
        choices=(4, 6, 13, 19),
        default=[],
        help="Read two separate inputs in the exit projection",
    )
    p.add_argument("--up40", action="store_true", help="Reuse low-resolution partial sums at model.11")
    p.add_argument("--join19", action="store_true", help="Read model.17 and model.13 directly at model.19")
    p.add_argument("--entry4", action="store_true", help="Project the 80x80 feature at model.4/cv1")
    args = p.parse_args()
    if not args.layers and not (args.tail or args.exit16):
        p.error("Select --layers, --tail or --exit16")
    data = rewrite(
        onnx.load(args.source),
        args.layers,
        args.split13,
        args.inner,
        args.front,
        args.neck,
        args.tail,
        args.exit16,
        args.blocks,
        args.entry4,
        args.up40,
        args.join19,
        args.exits,
    ).SerializeToString()
    with args.destination.open("xb") as f:
        f.write(data)
