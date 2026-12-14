"""Fold Concat(Split(x)[0], Split(x)[1], tail...) into Concat(x, tail...)."""
import argparse
from pathlib import Path

import onnx
from onnx import helper


def fold(graph):
    """Return the list of Concat names that consume a complete, ordered split on the same axis."""
    producers = {value: node for node in graph.node for value in node.output if value}
    changed = []
    for concat in graph.node:
        if concat.op_type != "Concat" or concat.domain or not concat.input:
            continue
        split = producers.get(concat.input[0])
        if split is None or split.op_type != "Split" or split.domain or len(split.output) < 2:
            continue
        prefix = len(split.output)
        if list(concat.input[:prefix]) != list(split.output) or len(concat.input) <= prefix:
            continue
        concat_attrs = {a.name: helper.get_attribute_value(a) for a in concat.attribute}
        split_attrs = {a.name: helper.get_attribute_value(a) for a in split.attribute}
        if concat_attrs.get("axis") != split_attrs.get("axis", 0):
            continue
        tail = list(concat.input[prefix:])
        del concat.input[:]
        concat.input.extend([split.input[0], *tail])
        changed.append(concat.name)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    model = onnx.load(args.source)
    onnx.checker.check_model(model)
    changed = fold(model.graph)
    if not changed:
        parser.error("No complete ordered Split → Concat input prefixes found.")
    onnx.checker.check_model(model)
    with args.candidate.open("xb") as output:
        output.write(model.SerializeToString())
    print(f"Rewrote {len(changed)} nodes: {', '.join(changed)}")


if __name__ == "__main__":
    main()
