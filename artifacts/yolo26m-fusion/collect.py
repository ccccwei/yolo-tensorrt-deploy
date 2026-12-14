from pathlib import Path
from statistics import median
import json,csv,gzip,hashlib,re
p=Path(__file__).parent
dest=Path('docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence/multiscale')
dest.mkdir(exist_ok=True)
def save(name,compress=False,alias=None):
 target=dest/(alias or str(name))
 target.parent.mkdir(parents=True,exist_ok=True)
 data=(p/name).read_bytes()
 if not str(name).endswith('.gz'):
  data=data.replace((str(Path.cwd())+'/').encode(),b'')
  if b'/home/aoi/' in data: raise ValueError(name)
 if compress:
  target=target.with_name(target.name+'.gz')
  data=gzip.compress(data,mtime=0)
 target.write_bytes(data)
for name in ('ranking.csv','sweep40-rebuild/results/join-512.json','sweep40-rebuild/results/join-256.json','groups.csv','join-256.json','join-512.json','long-stats.json','paired/compute.csv.gz','paired/runs.csv','paired/inputs.json','paired/stats.json','attention/check.log','mid/sweep15.json','mid/sweep16.json','mid/check.json','front/r2.json','front/first.json','softmax.json','first.json','middle.json','projections.json','forced.json'):
 save(name)
for name in ('compute.csv.gz','runs.csv','inputs.json','stats.json'):
 save('confirm/'+name)
save('confirm/results.json',True)
for name in ('long.json','long.log','paired/results.json','tuned.sass'):
 save(name,True)
for variant in ('previous','fused'):
 for image in ('bus','zidane'):
  for suffix in ('tsv','tsv.copies.tsv'):
   save(f'{variant}-{image}.{suffix}',True)
for variant in ('ncu-direct','ncu-bus'):
 for name in ('status.json','capture.log'):
  save(f'{variant}/{name}')
for tag in ('all','full2','soft','rebuild'):
 prefix='rebuild/optimized' if tag=='rebuild' else 'engines/'+tag
 save(prefix+'.build.json')
 save(prefix+'.layers.json',True)
 for suffix in ('','-coco'):
  label='rebuild' if tag=='rebuild' else 't-'+tag
  path=f'val-{label}{suffix}/report.json'
  record=json.loads((p/path).read_text())
  assert record['totals']['bit_differences']==0 and all(t['control_raw_sha256']==t['candidate_raw_sha256'] for t in record['images'])
  expected=hashlib.sha256((p/('libtuned.so' if tag!='rebuild' else 'rebuild/libmultiscale.so')).read_bytes()).hexdigest()
  assert record['engines']['candidate']['plugins_sha256']==[expected]
  save(path,True,'validation/'+tag+suffix+'.json')
save('warmups/replay.sh')
save('warmups/results.json',True)
save('selected/SHA256SUMS',alias='selected.sha256')
for batch in ('paired','confirm'):
 d=p/batch
 metrics=json.loads((d/'results.json').read_text())
 host={f.stem:float(re.search(r'Total Host Walltime: (\S+)',f.read_text()).group(1)) for f in sorted(d.glob('*.log'))}
 assert len(host)==32
 (dest/batch/'host-seconds.json').write_text(json.dumps(host,indent=2)+'\n')
 for k,c in metrics['summary'].items():
  sm=[int(v.split(',')[1]) for t in metrics['runs'] if t['engine']==k for v in t['gpu_samples'] if int(v.split(',')[4])>=90]
  print(k,c,median(sm),c['n']/sum(w for lab,w in host.items() if lab.endswith('-'+k)))
for title in ['projections','first','middle','softmax']:
 rec=json.loads((p/(title+'.json')).read_text())
 print(title,rec['passed'],rec.get('all_tactics_match'))
print('temperature range',min(int(s.split(',')[0]) for t in metrics['runs'] for s in t['gpu_samples']), max(int(s.split(',')[0]) for t in metrics['runs'] for s in t['gpu_samples']))
with (dest/'SHA256SUMS').open('w') as f:
 for x in sorted(dest.rglob('*')):
  if x.is_file() and x.name!='SHA256SUMS':
   print(hashlib.sha256(x.read_bytes()).hexdigest(),x.relative_to(dest),sep='  ',file=f)
