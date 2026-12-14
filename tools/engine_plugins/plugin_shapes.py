"""Fixed YOLO26m plugin contracts for shape inference during ONNX rewriting."""
from copy import deepcopy

import onnx
from onnx import TensorProto, helper

DOMAIN = "yolo.deploy"


def infer_shapes(model):
    # ONNX shape inference needs the fixed output contracts of upstream plugins.
    check = deepcopy(model)
    contracts = {
        "YoloRgbStem": [[1, 64, 320, 320]],
        "YoloQkvPackHWC8": [[1, 4, 32, 400], [1, 4, 32, 400], [1, 4, 64, 400], [1, 256, 20, 20]],
    }
    for node in check.graph.node:
        if node.domain == DOMAIN and node.op_type in contracts:
            for name, shape in zip(node.output, contracts[node.op_type], strict=True):
                check.graph.value_info.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    inferred = onnx.shape_inference.infer_shapes(check, strict_mode=True)
    return {v.name: (v.type.tensor_type.elem_type, [d.dim_value for d in v.type.tensor_type.shape.dim])
            for v in inferred.graph.value_info}
