"""Execute both exported detection heads in ONNX's CPU reference evaluator."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun
from onnx.utils import Extractor


class GatherElements(OpRun):
    # NumPy's choose path in ONNX 1.22 does not handle this many candidate indices.
    op_domain = ""

    def _run(self, data, indices, axis=0):
        return (np.take_along_axis(data, indices, axis=axis),)


BOXES = "/model.23/Mul_2_output_0"
LOGITS = "/model.23/Concat_1_output_0"
OUTPUTS = ["/model.23/ReduceMax_output_0", "/model.23/GatherElements_output_0", "output0"]


def head(path):
    model = onnx.shape_inference.infer_shapes(onnx.load(path), data_prop=True)
    extracted = Extractor(model).extract_model([BOXES, LOGITS], OUTPUTS)
    return ReferenceEvaluator(extracted, new_ops=[GatherElements])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    before, after = head(args.control), head(args.candidate)
    rng = np.random.default_rng(420)
    boxes = rng.uniform(0, 640, size=(1, 4, 8400)).astype(np.float32)
    sample = rng.normal(-3, 6, size=(1, 80, 8400)).astype(np.float32)
    tied = np.broadcast_to(np.tile(np.array([-90, 0., -0., 80, 84], np.float32), 1680),
                           (1, 80, 8400)).copy()
    half_rounded = sample.astype(np.float16).astype(np.float32)
    for name, logits in (("random", sample), ("fp16-rounded logits", half_rounded),
                         ("saturation, ties and signed zero", tied)):
        with np.errstate(over="ignore"):
            ref = before.run(None, {BOXES: boxes, LOGITS: logits})
            candidate = after.run(None, {BOXES: boxes, LOGITS: logits})
        for result_name, lhs, rhs in zip(OUTPUTS, ref, candidate):
            np.testing.assert_array_equal(lhs.view(np.uint32), rhs.view(np.uint32),
                                          err_msg=f"{name} / {result_name}")
        print(f"PASS {name}: 8,400 maxima, 24,000 selected scores and 300 × 6 output bits match.")


if __name__ == "__main__":
    main()
