from metrics import data,summary
from pathlib import Path
import json,gzip,collections,hashlib
p=Path(__file__).parent
q=p/'warmups'
groups=collections.defaultdict(list)
rec={}
for x in sorted((q/'data').glob('*.json')):
 v=data(json.loads(x.read_text()))
 assert len(v)==600
 groups[x.stem.split('-')[1]].extend(v)
 rec[x.stem]=dict(stats=summary(v),over=[i for i,t in enumerate(v,1) if t>=2.6],compute_ms=v)
 print(x.stem,rec[x.stem]['stats'],rec[x.stem]['over'][:3],rec[x.stem]['over'][-3:])
s={k:summary(v) for k,v in groups.items()}
assert list(map(len,groups.values()))==[2400,2400]
sha={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (p/'selected/optimized.engine',p/'selected/libmultiscale.so',Path('artifacts/grouped-topk-IAqxawtr/inputs/zidane.bin'))}
(q/'results.json').write_text(json.dumps(dict(sha256=sha,summary=s,runs=rec),indent=2)+'\n')
print(s)
d=p/'collect.py'
src=d.read_text()
if "save('warmups/" not in src:
 src=src.replace("save('selected/SHA256SUMS'", "save('warmups/replay.sh')\nsave('warmups/results.json',True)\nsave('selected/SHA256SUMS'")
 d.write_text(src)
