#!/usr/bin/env python3
"""Join TensorRT 8.x --exportLayerInfo and --exportProfile by exact engine-layer name."""

import argparse
import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def read_json(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def index_unique(rows, field):
    index = {row[field]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f'Duplicate layer names in {field}. Use matching unambiguous exports.')
    return index


def tensor_descriptions(tensors):
    return ' | '.join('{} {} {}'.format(tensor['Name'], 'x'.join(map(str, tensor['Dimensions'])),
                                        tensor['Format/Datatype']) for tensor in tensors)


def rank(inspector, profile):
    layers = index_unique(inspector['Layers'], 'Name')
    timings = index_unique([row for row in profile if 'name' in row], 'name')
    if layers.keys() != timings.keys():
        raise ValueError(f'Mismatched exports: missing profile entries {layers.keys() - timings.keys()}, '
                         f'missing inspector entries {timings.keys() - layers.keys()}')
    total_ms = sum(row['averageMs'] for row in timings.values())
    if total_ms <= 0:
        raise ValueError('No positive timing in profile')
    rows = []
    type_stats = defaultdict(lambda: {'layers': 0, 'nonzero': 0, 'mean_total_ms': 0.0})
    next_rank = 1
    for name in sorted(layers, key=lambda n: -timings[n]['averageMs']):
        layer = layers[name]
        timing = timings[name]
        layer_type = layer['LayerType']
        avg_ms = timing['averageMs']
        active = layer_type != 'NoOp' and avg_ms > 0
        metadata = layer.get('Metadata') or ''
        onnx_nodes = list(dict.fromkeys(re.findall(r'\[ONNX Layer: ([^\]]+)\]', metadata)))
        ops = {node.rsplit('/', 1)[-1] for node in onnx_nodes}
        conv_silu = layer.get('ParameterType') == 'Convolution' and {'Conv', 'Sigmoid', 'Mul'} <= ops
        rows.append({'rank': next_rank if active else '', 'name': name, 'layer_type': layer_type,
                     'average_ms': avg_ms, 'median_ms': timing['medianMs'],
                     'share_pct': round(100 * avg_ms / total_ms, 4),
                     'onnx_nodes_in_metadata': len(onnx_nodes), 'conv_sigmoid_mul': int(conv_silu),
                     'onnx_metadata': ' | '.join(onnx_nodes), 'tactic': layer.get('TacticName', ''),
                     'inputs': tensor_descriptions(layer['Inputs']),
                     'outputs': tensor_descriptions(layer['Outputs'])})
        next_rank += int(active)
        stats = type_stats[layer_type]
        stats['layers'] += 1
        stats['nonzero'] += int(avg_ms > 0)
        stats['mean_total_ms'] += avg_ms
    stats = {'samples': next((row['count'] for row in profile if 'count' in row), None),
             'inspector_layers': len(layers), 'ranked_layers': next_rank - 1,
             'sum_of_layer_means_ms': total_ms,
             'layers_with_multiple_source_nodes': sum(row['onnx_nodes_in_metadata'] > 1 for row in rows),
             'convolution_layers_with_sigmoid_mul': sum(row['conv_sigmoid_mul'] for row in rows),
             'by_layer_type': type_stats}
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layers_json', type=Path)
    parser.add_argument('profile_json', type=Path)
    parser.add_argument('output_csv', type=Path)
    args = parser.parse_args()
    rows, stats = rank(read_json(args.layers_json), read_json(args.profile_json))
    with args.output_csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
