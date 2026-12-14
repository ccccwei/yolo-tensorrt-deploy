"""CPU regression checks for the fixed YOLO26m export. Run from the repository root."""
from collections import Counter
import unittest

import numpy as np
import onnx
from onnx import numpy_helper

import fuse_dw_silu
import fuse_sppf
import fuse_stem
from fold_split_concat import fold
from widen_c3k import C3K_LAYERS, widen


def arrays(graph):
    return {t.name: numpy_helper.to_array(t) for t in graph.initializer}


class FastGraphTest(unittest.TestCase):
    def test_midpoint(self):
        midpoint = np.float32(0.18096923828125)
        values = np.array([midpoint, -midpoint, np.nextafter(midpoint, np.float32(0)), 0], np.float32)
        weights = np.broadcast_to(values[:, None], (4, 9))
        actual = fuse_dw_silu.coefficients(weights, values).astype(np.float16)
        expected = np.array([0.1810302734375, -0.1810302734375, 0.180908203125, 0], np.float16)
        np.testing.assert_array_equal(actual, np.broadcast_to(expected, (10, 4)))

    def test_fixed_export(self):
        model = onnx.load("weights/yolo26m.onnx")
        graph = model.graph
        nodes = {n.name: n for n in graph.node}
        original = arrays(graph)
        weight, bias = nodes["/model.0/conv/Conv"].input[1:]
        self.assertEqual(len(fold(graph)), 8)
        widen(model, C3K_LAYERS)
        wide = arrays(graph)
        for index in C3K_LAYERS:
            for branch in ("cv1", "cv2"):
                conv = nodes[f"/model.{index}/m.0/{branch}/conv/Conv"]
                self.assertEqual(conv.input[0], nodes[f"/model.{index}/cv1/act/Mul"].output[0])
                key = conv.input[1]
                zeros, kept = np.split(wide[key], 2, axis=1)
                np.testing.assert_array_equal(zeros, 0)
                np.testing.assert_array_equal(kept, original[key])
        fuse_stem.rewrite(model)
        packed = arrays(graph)[graph.node[0].input[1]]
        taps = packed[:-64].reshape(3, 64, 4, 4).transpose(1, 0, 2, 3).reshape(64, 12, 4)
        np.testing.assert_array_equal(taps[:, :9, :3].transpose(0, 2, 1), original[weight].reshape(64, 3, 9))
        np.testing.assert_array_equal(taps[:, 9:], 0)
        np.testing.assert_array_equal(taps[:, :, 3], 0)
        np.testing.assert_array_equal(packed[-64:], original[bias])
        fuse_dw_silu.rewrite(model)
        fuse_sppf.rewrite(model)
        plugins = Counter(n.op_type for n in graph.node if n.domain == "yolo.deploy")
        self.assertEqual(plugins, {"YoloRgbStem": 1, "YoloDwSilu": 6, "YoloSppfHWC8": 1})

    def test_reject_changed_graph(self):
        model = onnx.load("weights/yolo26m.onnx")
        with self.assertRaises(ValueError):
            widen(model, C3K_LAYERS)  # The original Split has not been folded into Concat.
        concat = next(n for n in model.graph.node if n.name == "/model.9/Concat")
        concat.input[1], concat.input[2] = concat.input[2], concat.input[1]
        with self.assertRaisesRegex(ValueError, "ordered SPPF"):
            fuse_sppf.rewrite(model)
        model.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 320
        with self.assertRaisesRegex(ValueError, "NCHW"):
            fuse_stem.rewrite(model)


if __name__ == "__main__":
    unittest.main()
