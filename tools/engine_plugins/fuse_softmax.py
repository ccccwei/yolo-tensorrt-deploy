"""Replace verified YOLO26m 400-wide FP16 attention softmax nodes only."""

import argparse
from pathlib import Path

import onnx

NAMES = ("/model.10/m/m.0/attn/", "/model.22/m.0/m.0.1/attn/")


def rewrite(model):
    if ("yolo.deploy", 1) not in {(i.domain, i.version) for i in model.opset_import}:
        raise ValueError("Requires yolo.deploy 1")
    by_name = {n.name: n for n in model.graph.node}
    for prefix in NAMES:
        sm = by_name[prefix + "Softmax"]
        matmul = by_name[prefix + "MatMul"]
        pack = by_name[prefix + "pack"]
        transpose = by_name[prefix + "Transpose"]
        if (
            sm.op_type != "Softmax"
            or sm.domain
            or len(sm.input) != 1
            or len(sm.output) != 1
            or {a.name: onnx.helper.get_attribute_value(a) for a in sm.attribute}
            not in ({"axis": -1}, {"axis": 3})
            or list(sm.input) != list(matmul.output)
            or matmul.op_type != "MatMul"
            or pack.op_type != "YoloQkvPackHWC8"
            or pack.domain != "yolo.deploy"
            or list(matmul.input) != [transpose.output[0], pack.output[1]]
            or list(transpose.input) != [pack.output[0]]
            or transpose.op_type != "Transpose"
            or {a.name: onnx.helper.get_attribute_value(a) for a in transpose.attribute}
            != {"perm": [0, 1, 3, 2]}
        ):
            raise ValueError(f"Unexpected graph at {prefix}")
        sm.op_type, sm.domain = "YoloSoftmax400", "yolo.deploy"
        del sm.attribute[:]
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = rewrite(onnx.load(a.source)).SerializeToString()
    with a.output.open("xb") as fp:
        fp.write(data)
