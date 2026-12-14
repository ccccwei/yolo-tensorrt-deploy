import csv,collections,statistics
from pathlib import Path
p=Path(__file__).parent
groups=[('k2',[2],[2]),('k3',[3],[3]),('dual',[4,5,10],[4]),('narrow',[6,7,8,9],[5,6,7,8]),('inner',[11,12],[9]),('k13',[13],[10]),('k25',[25],[22]),('neck',[84,85,86],[81]),('dual16',[87,88,93],[82]),('inner16',[94,95],[87]),('exit16',[96],[88])]
for image in ['bus','zidane']:
 old,tail=([None]+list(csv.DictReader((p/f'{variant}-{image}.csv').open())) for variant in ['old','tail'])
 def total(rows,indices,key):
  return sum(float(rows[i][key]) for i in indices)
 def summary(rows,ids):
  return [round(total(rows,ids,k)/s,3) for k,s in [('trace_us',1),('dram_bytes',1e6),('l2_sectors',1e3),('tensor_instructions',1),('shared_load_conflicts',1),('shared_store_conflicts',1)]]
 print(image)
 for k,i,j in groups+[('all',range(1,len(old)),range(1,len(tail)))]:
  a,b=summary(old,i),summary(tail,j)
  print(k,a,'->',b) if image=='bus' or k in ('all','neck') else None
 if image!='bus':continue
 for v,ids in [(old,[2,3,4,6,7,13,25,84,85,86]),(tail,[2,3,4,5,6,10,22,81,82,87,88,11,23])]:
  print('index','regs,smem(KiB),exec%,theor%,tensor%,dram%,long%,math%,wait%,issue%,barrier%,eligible,clock')
  for i in ids:print(i,*[round(float(v[i][k])/(1024 if 'bytes' in k else 1),2) for k in 'registers_per_thread dynamic_shared_bytes occupancy_pct theoretical_occupancy_pct tensor_pct dram_pct long_scoreboard_pct math_pipe_throttle_pct wait_pct issue_pct barrier_pct eligible_warps_per_scheduler sm_MHz'.split()])
 print('top',[(r['kernel_index'],r['trace_us'],r['tensor_pct'],r['dram_pct']) for r in sorted(tail[1:],key=lambda x:-float(x['trace_us']))[:14]])
