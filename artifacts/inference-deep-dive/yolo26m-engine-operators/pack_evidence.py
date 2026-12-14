"""Collapse this run into portable evidence; keep full trtexec logs/plans under artifacts/."""
from pathlib import Path
import csv
import json
import gzip
import statistics
import hashlib
import re
from collections import Counter
w=Path('artifacts/inference-deep-dive/yolo26m-engine-operators')
target=Path('docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence')
target.mkdir(exist_ok=True)
reports={}
checks={}
manifest={}
rounds=[]
timings=[]
telemetry=[]
for f in sorted(w.glob('*measure/results.json')):
    stage=f.parent.name
    results=json.loads(f.read_text())
    manifest[stage]=json.loads((f.parent/'inputs.json').read_text())
    summary=results['summary']
    pair={(r['round'],r['image'],r['engine']):r['p50_ms'] for r in results['runs']}
    for name,s in summary.items():
        if 'control' in summary:
            differences=[pair[i,img,'control']-v for (i,img,k),v in pair.items() if k==name]
            s.update(wins_vs_control=sum(d>0 for d in differences), paired_median_saving_us=round(statistics.median(differences)*1000,3))
    reports[stage]=summary
    for r in results['runs']:
        prefix=f"{r['round']}-{r['image']}-{r['engine']}"
        path=f.parent/(prefix+'.json.gz')
        raw=json.load(gzip.open(path))
        assert len(raw)==r['n'] and statistics.median(v['computeMs'] for v in raw)==r['p50_ms']
        for v in raw: timings.append((stage,r['round'],r['image'],r['engine'],v['computeMs']))
        for i,s in enumerate(r['gpu_samples']):
            telemetry.append((stage,r['round'],r['image'],r['engine'],i,*[v.strip() for v in s.split(',')]))
        rounds.append((stage,r['round'],r['image'],r['engine'],r['n'],r['p50_ms'],r['p95_ms'],r['p99_ms']))
for dataset in ['coco-','validation-']:
    for p in sorted(w.glob(dataset+'*/report.json')):
        r=json.loads(p.read_text());checks[p.parent.name]={**r['totals'],'control_sha256':r['engines']['control']['engine_sha256'],'candidate_sha256':r['engines']['candidate']['engine_sha256'],'detail_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        if dataset=='coco-':
            # Include per-image hashes for verifying the exact test inputs and raw outputs.
            rows=[(x['image'],x['image_sha256'],x['control_raw_sha256'],x['candidate_raw_sha256'],x['bit_differences'],int(x['detections_identical'])) for x in r['images']]
            with gzip.open(target/(p.parent.name+'.csv.gz'),'wt',encoding='utf-8',newline='') as f:
                writer=csv.writer(f);writer.writerow(['image','image_sha256','control_raw_sha256','candidate_raw_sha256','fp32_bit_differences','identical_detections']);writer.writerows(rows)
for file,data in [('summary.json',reports),('validation.json',checks),('manifest.json',manifest)]:
    (target/file).write_text(json.dumps(data,indent=2)+'\n')
for path,fields,rows in [('rounds.csv',['stage','round','input','engine','samples','p50_ms','p95_ms','p99_ms'], rounds),('gpu-compute.csv.gz',['stage','round','input','engine','compute_ms'],timings),('gpu-telemetry.csv.gz',['stage','round','input','engine','sample','temperature_C','sm_MHz','mem_MHz','W','utilization_pct','memory_used_MiB'],telemetry)]:
    f=gzip.open(target/path,'wt',encoding='utf-8',newline='') if path.endswith('.gz') else (target/path).open('w',newline='')
    with f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(fields);writer.writerows(rows)
print(len(reports),len(checks),len(timings))
