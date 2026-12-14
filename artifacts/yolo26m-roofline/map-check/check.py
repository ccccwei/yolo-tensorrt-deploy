"""Offline check for the exact December fast 8.6.1 build. Kernel numbers start at 0."""
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

src = Path('artifacts/yolo26m-sub3')
layers = json.loads((src/'selected/fast.layers.json').read_text())['Layers']
profile = json.loads((src/'fast.profile.json').read_text())[1:]
rows = list(csv.DictReader((src/'fast.tsv').open(), delimiter='\t'))
assert [l['Name'] for l in layers] == [l['name'] for l in profile]
assert len(set(l['Name'] for l in layers)) == len(layers)
assert not list(csv.DictReader((src/'fast.tsv.copies.tsv').open(),delimiter='\t'))
traces = [[r for r in rows if int(r['request']) == i] for i in (1,2,3,4)]
kernels = traces[0]
for trace in traces:
    assert len({(r['stream'],r['context'],r['correlation']) for r in trace}) == 1
    assert [tuple(r.values())[6:] for r in trace] == [tuple(r.values())[6:] for r in kernels]
    assert all(int(a['start_ns']) < int(b['start_ns']) for a,b in zip(trace,trace[1:]))
print('Kernels, names, signatures',len(kernels),len({r['kernel'] for r in kernels}),len({tuple(r.values())[6:] for r in kernels}))

def tensor_bytes(t, pad=False):
    desc = t['Format/Datatype']
    assert 'FP16' in desc or 'FP32' in desc
    dims = list(t['Dimensions'])
    align = re.search('channel % ([0-9]+)', desc)
    if pad and align:
        factor = int(align.group(1))
        dims[1] = (dims[1]+factor-1)//factor*factor
    return math.prod(dims)*(2 if 'FP16' in desc else 4)

def layer_counts(l):
    inputs,outputs = l['Inputs'],l['Outputs']
    io = sum(tensor_bytes(t) for t in inputs+outputs)
    padded_io = sum(tensor_bytes(t,True) for t in inputs+outputs)
    out = math.prod(outputs[0]['Dimensions'])
    mac = weights = 0
    if l.get('ParameterType')=='Convolution':
        assert l['Weights']['Type']==l['Bias']['Type']=='Half'
        weights=2*(l['Weights']['Count']+l['Bias']['Count'])
        mac = out*l['Weights']['Count']//l['OutMaps']
        assert mac==out*math.prod(l['Kernel'])*inputs[0]['Dimensions'][1]//l['Groups']
    elif l.get('ParameterType')=='MatrixMultiply':
        mac=out*inputs[0]['Dimensions'][-2 if l['MatrixOpA']=='TRANSPOSE' else -1]
    elif l.get('PluginType')=='YoloRgbStem':
        mac=out*27
    elif l.get('PluginType')=='YoloDwSilu':
        mac=out*9
    return mac,weights,io+weights,padded_io+weights

plugins = {'YoloRgbStem':'yolo_stem7rgbStem','YoloDwSilu':'yolo_depthwise9depthwise',
           'YoloSppfHWC8':'yolo_sppf4sppf','YoloQkvPackHWC8':'yolo_attention4pack'}
classes = {'PointWiseV2':'generatedNativePointwise', 'CaskSoftMaxV2':'xmma_softmax',
           'Reformat':'permutationKernel|cuInt8|genericReformat','Resize':'ResizeVectorized'}
j=0
out=[]
totals=Counter()
for i,(l,p) in enumerate(zip(layers,profile)):
    kind=l['LayerType']
    if kind in ['Constant','NoOp']:
        assert p['averageMs']==0
        continue
    assert p['averageMs']>0
    start=j
    name=kernels[j]['kernel']
    if 'TacticName' in l:
        assert l['TacticName'] in name,(i,j,l['Name'],name)
        if l['TacticName'].endswith('_aACCESS') and l.get('Activation')=='GENERIC':
            assert l.get('PointWiseExpressionOperations')
            assert kernels[j+1]['kernel']=='generatedNativePointwise'
            j+=1
    elif kind=='Myelin':
        assert i==len(layers)-1 and name.startswith('__myl_')
        assert all(r['kernel'].startswith('__myl_') for r in kernels[j:])
        j=len(kernels)-1
    elif kind=='PluginV2':
        assert plugins[l['PluginType']] in name
    else:
        assert re.search(classes[kind],name),(i,j,l['Name'],name)
    j+=1
    mac,weights,lb,pb=layer_counts(l)
    if j-start!=1: print('multi',i,start,j-1,mac,lb,'padded',pb)
    totals[kind]+=lb
    out.append((i,kind,start,j-1,mac,weights,lb,pb,l['Name']))
assert j==len(kernels)
print('active layers, mac, W+B, logical bytes, format aligned bytes',len(out),*[sum(r[c] for r in out) for c in range(4,8)])
print(totals)
with Path(__file__).with_name('check.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('index kind first last mac weights_bias boundary_bytes aligned_bytes name'.split())
    w.writerows(out)
