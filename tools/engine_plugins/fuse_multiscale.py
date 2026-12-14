"""Build three nested YOLO26m fusion experiments from the same narrow.onnx."""

import argparse
from pathlib import Path

import onnx

if __package__:
    from . import fuse_front, fuse_mid, fuse_projections, fuse_softmax
else:
    import fuse_front
    import fuse_mid
    import fuse_projections
    import fuse_softmax


def rewrite(model, stage):
    model = fuse_projections.rewrite(
        model,
        [2, 13, 25],
        split13=True,
        inner=True,
        front=True,
        neck=True,
        tail=True,
        blocks=(4, 6, 13, 19),
        exits=(4, 6, 13, 19),
        entry4=True,
        up40=True,
        join19=True,
    )
    if stage == "branches":
        return model
    model = fuse_front.rewrite(fuse_mid.rewrite(model))
    return fuse_softmax.rewrite(model) if stage == "fused" else model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("branches", "conv", "fused"), default="fused")
    args = parser.parse_args()
    payload = rewrite(onnx.load(args.source), args.stage).SerializeToString()
    with args.output.open("xb") as dst:
        dst.write(payload)
