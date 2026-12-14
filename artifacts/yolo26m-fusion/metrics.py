from pathlib import Path
from statistics import median,mean
import json, csv, gzip, sys, collections
p=Path(__file__).parent
def summary(v):
 v=sorted(v)
 return dict(n=len(v),p50_ms=median(v),p95_ms=v[round(.95*(len(v)-1))],p99_ms=v[round(.99*(len(v)-1))],max_ms=max(v),mean_ms=round(mean(v),6),ge_2_6=sum(t>=2.6 for t in v),ge_3=sum(t>=3 for t in v))
def data(rows):
 assert all(r['computeMs']>0 and not (r['h2dMs'] or r['d2hMs']) for r in rows)
 return [r['computeMs'] for r in rows]
def paired(group):
 d=p/group
 b=json.loads((d/'results.json').read_text())
 vals=collections.defaultdict(list)
 pairs=collections.defaultdict(dict)
 with gzip.open(d/'compute.csv.gz','wt',newline='') as f:
  w=csv.writer(f)
  w.writerow(['round','image','engine','iteration','compute_ms'])
  for run in b['runs']:
   r,im,k=run['round'],run['image'],run['engine']
   with gzip.open(d/f'{r}-{im}-{k}.json.gz') as fp:
    v=data(json.load(fp))
   assert all(summary(v)[key]==run[key] for key in ('p50_ms','p95_ms','p99_ms','n'))
   vals[k]+=v
   w.writerows((r,im,k,i,t) for i,t in enumerate(v,1))
   pairs[k][r,im]=median(v)
 result={k:summary(v) for k,v in vals.items()}
 for k,v in result.items():
  print(k,v)
  assert all(v[a]==b['summary'][k][a] for a in b['summary'][k])
 keys=list(b['summary'])
 diff={}
 for a,c in list(zip(keys,keys[1:]))+[(keys[0],keys[-1]),(keys[1],keys[-1]),(keys[0],keys[2])]:
  dv=[round((pairs[a][x]-pairs[c][x])*1000,3) for x in sorted(pairs[a])]
  diff[a+'-'+c]=dv
  print(a,c,median(dv),min(dv),max(dv),sum(x>0 for x in dv),round(100*(1-result[c]['p50_ms']/result[a]['p50_ms']),3))
 print('telemetry',[(k,min(z),max(z)) for k in keys for z in [[int(m.split(',')[1]) for t in b['runs'] if t['engine']==k for m in t['gpu_samples'] if int(m.split(',')[4])>85]] if z])
 (d/'stats.json').write_text(json.dumps(dict(summary=result,pair_order=[list(x) for x in sorted(pairs[keys[0]])],p50_savings_us=diff),indent=2)+'\n')
if __name__=='__main__':
 for group in sys.argv[1:]:
  if (p/group).is_dir(): paired(group)
  else:
   result=summary(data(json.loads((p/(group+'.json')).read_text())))
   print(group,result)
   (p/(group+'-stats.json')).write_text(json.dumps(result,indent=2)+'\n')
