#!/usr/bin/env python3
"""Count the static Conv and MatMul work in this project's exported YOLO26m."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from math import prod
from pathlib import Path

import onnx


def analyze(path):
    model_bytes = path.read_bytes()
    model = onnx.load_from_string(model_bytes)
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True).graph
    shapes = {tensor.name: tuple(tensor.dims) for tensor in graph.initializer}
    for value in (*graph.input, *graph.value_info, *graph.output):
        dimensions = value.type.tensor_type.shape.dim
        if all(dim.HasField('dim_value') for dim in dimensions):
            shapes[value.name] = tuple(dim.dim_value for dim in dimensions)

    rows = []
    conv_parameters = set()
    macs = Counter()
    for node in graph.node:
        if node.op_type not in ('Conv', 'MatMul'):
            continue
        inputs = [shapes[name] for name in node.input]
        output = shapes[node.output[0]]
        if node.op_type == 'Conv':
            # ONNX W is [Cout, Cin/group, kH, kW], including for depthwise Conv.
            reduction_size = prod(inputs[1][1:])
            conv_parameters.update(node.input[1:])
        else:
            # All MatMuls here have rank >= 2. Output includes broadcast batch dims.
            if min(len(inputs[0]), len(inputs[1])) < 2 or inputs[0][-1] != inputs[1][-2]:
                raise ValueError(f'Unexpected MatMul shape in {node.name}: {inputs}')
            reduction_size = inputs[0][-1]
        mac = prod(output) * reduction_size
        macs[node.op_type] += mac
        # A hypothetical unfused layer: read every input once, write every output once, all FP16.
        logical_bytes = 2 * (sum(prod(shape) for shape in inputs) + prod(output))
        rows.append({'node': node.name, 'op': node.op_type,
                     'input_shapes': ';'.join('x'.join(map(str, shape)) for shape in inputs),
                     'output_shape': 'x'.join(map(str, output)), 'mac': mac,
                     'logical_fp16_bytes': logical_bytes,
                     'logical_flop_per_byte': round(2 * mac / logical_bytes, 4)})

    parameter_elements = sum(prod(shapes[name]) for name in conv_parameters)
    if conv_parameters != {tensor.name for tensor in graph.initializer}:
        raise ValueError('This report expects all export initializers to be convolution weights/biases')
    histogram = Counter(node.op_type for node in graph.node)
    return rows, {'sha256': hashlib.sha256(model_bytes).hexdigest(),
                  'onnx_version': onnx.__version__, 'nodes': len(graph.node),
                  'operator_counts': dict(sorted(histogram.items())),
                  'parameter_tensors': len(conv_parameters), 'parameter_elements': parameter_elements,
                  'mac_by_operator': dict(macs), 'conv_matmul_flop': 2 * sum(macs.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('onnx', type=Path)
    parser.add_argument('--layers-csv', type=Path, help='Write per-operator static costs')
    args = parser.parse_args()
    rows, summary = analyze(args.onnx)
    if args.layers_csv:
        with args.layers_csv.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
