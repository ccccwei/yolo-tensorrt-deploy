"""Test the production stem weights and Pad axis, then compare Conv and SiLU on CPU."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def extract_stem(path, padded):
    graph = onnx.load(path).graph
    nodes = {n.name: n for n in graph.node}
    init = {w.name: w for w in graph.initializer}
    names = ["/model.0/conv/Conv", "/model.0/act/Sigmoid", "/model.0/act/Mul"]
    selected = [nodes[n] for n in (["stem_pad/Pad"] if padded else []) + names]
    initializer_names = [s for n in selected for s in n.input if s in init]
    # Smaller spatial extent keeps the pure CPU reference quick. Kernel weights,
    # zero fill, stride and spatial padding come straight from the export.
    declared = helper.make_tensor_value_info
    input_info = declared("images", TensorProto.FLOAT, [1, 3, 18, 23])
    outputs = [declared(nodes[k].output[0], TensorProto.FLOAT, [1, 64, 9, 12]) for k in (names[0], names[2])]
    if padded:
        outputs.append(declared("stem_pad/images8", TensorProto.FLOAT, [1, 8, 18, 23]))
    subgraph = helper.make_graph(selected, "stem", [input_info], outputs, [init[s] for s in initializer_names])
    stem = helper.make_model(subgraph, opset_imports=[helper.make_opsetid("", 16)])
    onnx.checker.check_model(stem, full_check=True)
    return (ReferenceEvaluator(stem), numpy_helper.to_array(init[nodes[names[0]].input[1]]),
            numpy_helper.to_array(init[nodes[names[0]].input[2]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    original, old_weights, bias = extract_stem(args.original, False)
    candidate, new_weights, new_bias = extract_stem(args.candidate, True)
    np.testing.assert_array_equal(new_weights[:, :3].view(np.uint32), old_weights.view(np.uint32))
    np.testing.assert_array_equal(bias.view(np.uint32), new_bias.view(np.uint32))
    assert np.count_nonzero(new_weights[:, 3:].view(np.uint32)) == 0
    rng = np.random.default_rng(316)
    shape = (1, 3, 18, 23)
    for name, image in (("image [0,1]", rng.random(shape, dtype=np.float32)),
                        ("zero", np.zeros(shape, np.float32)),
                        ("signed", rng.uniform(-2, 2, shape).astype(np.float32))):
        with np.errstate(over="ignore", invalid="ignore"):
            ref = original.run(None, {"images": image})
            result = candidate.run(None, {"images": image})
        np.testing.assert_array_equal(image.view(np.uint32), result[2][:, :3].view(np.uint32))
        assert np.count_nonzero(result[2][:, 3:].view(np.uint32)) == 0
        # Two FP32 reduction orders can round differently. Bound error by the
        # sum of absolute products for each output channel, not by |sum|, which
        # can be small through cancellation. The same bound is scaled by two
        # for SiLU (slope magnitude < 1.1 plus elementwise rounding).
        magnitude = abs(image).max() * abs(old_weights.astype(np.float64)).sum(axis=(1, 2, 3)) + abs(bias)
        conv_bound = 2 * (2 * 8 * 3 * 3 + 1) * np.finfo(np.float32).eps * (magnitude + 1)
        errors = []
        for lhs, rhs, factor in zip(ref, result, [1, 2]):
            delta = abs(lhs - rhs)
            assert np.isfinite(delta).all()
            assert (delta <= (factor * conv_bound)[None, :, None, None]).all()
            errors.append(delta.max())
        print(f"PASS {name}, max absolute FP32 error: Conv={errors[0]:.9g}, SiLU={errors[1]:.9g}")


if __name__ == "__main__":
    main()
