import gzip,json,csv,io,hashlib,re
from pathlib import Path
from statistics import median
d=Path(__file__).parent
dest=Path('docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence/ncu')
def save(data,name):
 data=data.replace(str(Path.cwd()).encode()+b"/",b'')
 assert b"/home/" not in data
 p=dest/name
 p.parent.mkdir(exist_ok=True,parents=True)
 p.write_bytes(gzip.compress(data,mtime=0) if name.endswith('.gz') else data)
def cp(x,name): save((d/x).read_bytes(),name)
for name in ('combo','combo-coco','narrow1','narrow1-coco','narrow','rebuild','rebuild-coco'):
 p=d/f'val-{name}/report.json'
 if not p.is_file():continue
 z=json.loads(p.read_text())
 t=z['totals']
 print(name,t['bit_differences'],t['checked_raw_fp32'])
 assert name=='narrow' or t['bit_differences']==0 and t['detections_identical_images']==t['images']
 save(p.read_bytes(),f'validation/{name}.json.gz')
for name in ('k2-trial/audit.json','k2-trial/choices.jsonl','k2-trial/trial.layers.json','narrow-check.json','narrow-base.layers.json','narrow-base.build.json','ncu-paired/results.json','ncu-paired/runs.csv','rebuild/combined.build.json','rebuild/combined.layers.json','combo-long.log'):
 if not (d/name).exists():continue
 cp(name,name+('.gz' if (d/name).stat().st_size>10500 else ''))
runs=json.loads((d/'ncu-paired/results.json').read_text())['runs']
if (d/'combo-long.json').exists():
 runs.append(dict(engine="long",round=1,image="bus",n=10000))
times=io.StringIO()
w=csv.writer(times,lineterminator='\n')
w.writerow(['engine','round','image','i','compute_ms'])
samples={};wall={};pairs={}
for record in runs:
 label,idx,im=record['engine'],record['round'],record['image']
 prefix='combo-long' if label=='long' else f'ncu-paired/{idx}-{im}-{label}'
 data=d/(prefix+'.json')
 items=json.loads(data.read_bytes() if data.exists() else gzip.decompress((d/(prefix+'.json.gz')).read_bytes()))
 assert len(items)==record['n'] and not any(v['h2dMs'] or v['d2hMs'] for v in items)
 vs=[v['computeMs'] for v in items]
 wall[label]=wall.get(label,0)+float(re.search(r'Total Host Walltime: ([0-9.]+) s',(d/(prefix+'.log')).read_text())[1])
 samples.setdefault(label,[]).extend(vs)
 if label!='long':
  assert median(vs)==record['p50_ms']
  pairs.setdefault((idx,im),{})[label]=record['p50_ms']
 for j,v in enumerate(vs):w.writerow([label,idx,im,j,v])
save(times.getvalue().encode(),'compute.csv.gz')
summary={}
for key,vs in sorted(samples.items()):
 s=sorted(vs); n=len(vs)
 summary[key]=dict(n=n,p50=median(vs),p95=s[round(.95*(n-1))],p99=s[round(.99*(n-1))],max=s[-1],ge_3_ms=sum(x>=3 for x in vs),qps=round(n/wall[key],2),wall_s=round(wall[key],6))
 print(key,summary[key])
for key in ('fast','wide','narrow'):
 delta=[round((r[key]-r['combo'])*1000,4) for r in pairs.values()]
 print(key,'minus combo',delta,median(delta))
 summary[key]['minus_combo_us']=delta
if 'long' in samples:
 summary['long'].update(first_1000=median(samples['long'][:1000]),last_1000=median(samples['long'][-1000:]))
save((json.dumps(summary,indent=2)+'\n').encode(),'timings.json')
