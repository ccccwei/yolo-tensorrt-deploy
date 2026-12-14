"""Check ordered Split/Concat folding and reject near-matching graphs on CPU."""
from copy import deepcopy
import unittest

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from fold_split_concat import fold


def fixture():
    # Unequal partition lengths catch implementations that assume equal halves.
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 7, 2, 2])
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT16, [1, 1, 2, 2])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 8, 2, 2])
    branch = helper.make_tensor_value_info("right", TensorProto.FLOAT16, [1, 4, 2, 2])
    graph = helper.make_graph([
        helper.make_node("Split", ["x", "sizes"], ["left", "right"], axis=1),
        helper.make_node("Concat", ["left", "right", "z"], ["out"], name="join", axis=1),
    ], "split_concat", [x, z], [out, branch],
        initializer=[numpy_helper.from_array(np.array([3, 4], np.int64), "sizes")])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])


class SplitConcatTest(unittest.TestCase):
    def test_bits_and_other_branch(self):
        model = fixture()
        result = deepcopy(model)
        self.assertEqual(fold(result.graph), ["join"])
        self.assertEqual(list(result.graph.node[1].input), ["x", "z"])
        self.assertEqual(result.graph.node[0], model.graph.node[0])
        x = np.random.default_rng(99).integers(0, 65536, (1, 7, 2, 2), dtype=np.uint16)
        x.flat[:6] = [0, 0x8000, 0x7C00, 0xFC00, 0x7C01, 0xFFFF]
        inputs = {"x": x.view(np.float16), "z": x[:, :1].view(np.float16)}
        before = ReferenceEvaluator(model).run(None, inputs)
        after = ReferenceEvaluator(result).run(None, inputs)
        for expected, actual in zip(before, after):
            np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))

    def test_reject_partial_reordered_interleaved_or_repeated(self):
        for inputs in [["left", "z"], ["right", "left", "z"],
                       ["left", "z", "right"], ["left", "left", "z"]]:
            with self.subTest(inputs=inputs):
                model = fixture()
                concat = model.graph.node[1]
                del concat.input[:]
                concat.input.extend(inputs)
                self.assertEqual(fold(model.graph), [])
                self.assertEqual(list(concat.input), inputs)

    def test_reject_different_axis_or_custom_domain(self):
        for name in ["axis", "domain"]:
            with self.subTest(name=name):
                model = fixture()
                if name == "axis":
                    model.graph.node[1].attribute[0].i = 2
                else:
                    model.graph.node[0].domain = "other"
                self.assertEqual(fold(model.graph), [])


if __name__ == "__main__":
    unittest.main()
