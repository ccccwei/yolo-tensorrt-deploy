"""Replace the two fixed YOLO26m neck Resize → Concat pairs with a TensorRT plugin."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PLUGIN = "YoloResizeConcatHWC8"
DOMAIN = "yolo.deploy"


def rewrite(model):
    onnx.checker.check_model(model)
    if not any(op.domain == "" and op.version == 16 for op in model.opset_import):
        raise ValueError("Expected the opset 16 YOLO26m export.")
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    producers = {output: node for node in graph.node for output in node.output}
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: (v.type.tensor_type.elem_type, [d.dim_value for d in v.type.tensor_type.shape.dim])
              for v in inferred.graph.value_info}
    removals, replacements = set(), {}
    for resize_number, side in [(11, 20), (14, 40)]:
        resize = nodes[f"/model.{resize_number}/Resize"]
        concat = nodes[f"/model.{resize_number + 1}/Concat"]
        if (resize.domain or concat.domain or resize.op_type != "Resize" or concat.op_type != "Concat"
                or len(resize.input) != 3 or resize.input[1] or len(resize.output) != 1
                or len(concat.input) != 2 or concat.input[0] != resize.output[0]
                or len(concat.output) != 1):
            raise ValueError(f"Unsupported wiring at {resize.name}")
        attrs = {a.name: helper.get_attribute_value(a) for a in resize.attribute}
        if (attrs.get("mode") != b"nearest" or attrs.get("nearest_mode") != b"floor"
                or attrs.get("coordinate_transformation_mode") != b"asymmetric"
                or set(attrs) - {"mode", "nearest_mode", "coordinate_transformation_mode", "cubic_coeff_a"}
                or {a.name: helper.get_attribute_value(a) for a in concat.attribute} != {"axis": 1}):
            raise ValueError(f"Unsupported attributes at {resize.name}")
        scale = producers[resize.input[2]]
        if (scale.op_type != "Constant" or scale.domain or len(scale.attribute) != 1
                or scale.attribute[0].name != "value"
                or not np.array_equal(numpy_helper.to_array(scale.attribute[0].t), [1, 1, 2, 2])):
            raise ValueError(f"Expected fixed 2x spatial scaling at {resize.name}")
        if (shapes.get(resize.input[0]) != (TensorProto.FLOAT, [1, 512, side, side])
                or shapes.get(concat.input[1]) != (TensorProto.FLOAT, [1, 512, 2 * side, 2 * side])):
            raise ValueError(f"Expected fixed FP32 graph tensors at {resize.name}")
        if (sum(list(node.input).count(resize.output[0]) for node in graph.node) != 1
                or any(v.name == resize.output[0] for v in graph.output)):
            raise ValueError(f"Intermediate has additional consumers at {resize.name}")
        removals.add(resize.name)
        if (sum(list(node.input).count(scale.output[0]) for node in graph.node) == 1
                and all(item.name != scale.output[0] for item in graph.output)):
            removals.add(scale.name)
        replacements[concat.name] = helper.make_node(
            PLUGIN, [resize.input[0], concat.input[1]], list(concat.output),
            name=f"/neck_fusion/{resize_number}/ResizeConcat", domain=DOMAIN)
    retained = [replacements.get(n.name, n) for n in graph.node if n.name not in removals]
    del graph.node[:]
    graph.node.extend(retained)
    if not any(op.domain == DOMAIN for op in model.opset_import):
        model.opset_import.extend([helper.make_opsetid(DOMAIN, 1)])
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = rewrite(onnx.load(args.source)).SerializeToString()
    with args.candidate.open("xb") as output:
        output.write(result)
