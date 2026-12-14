"""Replace model.2's two plugin launches with one that retains the first output."""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def rewrite(model):
    onnx.checker.check_model(model)
    g = model.graph
    nodes = {n.name: n for n in g.node}
    cv = nodes["/model.2/cv1/Projection"]
    dual = nodes["/model.2/m.0/Dual"]
    coefficients = {t.name: (t.data_type, list(t.dims)) for t in g.initializer}
    if (
        cv.domain != "yolo.deploy"
        or dual.domain != cv.domain
        or cv.op_type != "YoloProjection"
        or dual.op_type != "YoloDual"
        or len(cv.output) != 1
        or len(dual.output) != 2
        or len(cv.input) != 2
        or len(dual.input) != 2
        or cv.output[0] != dual.input[0]
        or cv.attribute
        or dual.attribute
        or coefficients.get(cv.input[1]) != (TensorProto.FLOAT, [16512])
        or coefficients.get(dual.input[1]) != (TensorProto.FLOAT, [4160])
    ):
        raise ValueError("Unexpected model.2 projection pair")
    fused = helper.make_node(
        "YoloFront",
        [*cv.input, dual.input[1]],
        [*cv.output, *dual.output],
        name="/model.2/Front",
        domain=cv.domain,
    )
    cv.CopyFrom(fused)
    g.node.remove(dual)
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    result = rewrite(onnx.load(args.source))
    with args.dest.open("xb") as fd:
        fd.write(result.SerializeToString())
