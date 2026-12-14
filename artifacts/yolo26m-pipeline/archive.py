from pathlib import Path
import statistics,json,gzip,hashlib,shutil,re,sys
p=Path(__file__).parent
e=Path('docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence/pipeline')
e.mkdir(parents=True,exist_ok=True)
def save(name,alias=None,compress=False):
    src=p/name
    if not src.exists():
        if strict:raise ValueError(name)
        return
    f=e/(alias or name)
    f.parent.mkdir(parents=True,exist_ok=True)
    data=src.read_bytes()
    if not f.name.endswith('.gz'):
        data=data.replace((str(Path.cwd())+'/').encode(),b'')
        if b'/home/aoi/' in data:
            raise ValueError(name)
    if compress:
        data=gzip.compress(data,mtime=0)
        f=f.with_name(f.name+'.gz')
    f.write_bytes(data)
strict='--strict' in sys.argv
save('selected/SHA256SUMS','selected.sha256')
save('first-selected/SHA256SUMS','first-selected.sha256')
for v in ('previous','tiles','final','joins'):
    for kind in ('resources','sass'):
        save(f'{v}.{kind}',compress=True)
for v in ('base','tiles','exits','final','joins'):
    for im in ('bus','zidane'):
        for ext in ('tsv','tsv.copies.tsv'):
            save(f'{v}-{im}.{ext}',compress=True)
for v in ('exits','final','joined','separate','full','wide'):
    for ext in ('layers.json','build.json'):
        save(f'variants/{v}.{ext}',compress=ext=='layers.json')
for ext in ('layers.json','build.json'):
    save(f'rebuild/optimized.{ext}',compress=ext=='layers.json')
    save(f'rebuilt-joins/optimized.{ext}',compress=ext=='layers.json')
for split in (512,256):
    save(f'pad{split}/join-{split}.json')
    save(f'pad{split}.cu',alias=f'configs/pad{split}.cu.txt')
for name in ('tiles128/join-128.json','tiles256b/join-256.json','neck/exits/all128/join-128.json','neck/exits/all256/join-256.json','m11/join-256.json','m76/join-256.json','neck/check61.json','neck/check69.json','mid128/packed22.json','mid128/packed23.json','cbench64/join-128.json','cbench128/join-256.json','xbench64/join-128.json','xbench128/join-256.json','cases'):
    save(name)
for n in ('comb64','comb128','extra64','extra128','more11','more76'):
    save(n+'.cu',alias='configs/'+n+'.cu.txt')
for seed in range(23,27):
    for k in [61,69]:save(f'neck/confirm-{k}-{seed}.json')
for n in ('check_attention','check_wide','check_front','projections','joins'):
    save('check/'+n+'.json')
for n in ('tiles-fixed','tiles-coco','exits-fixed','exits-coco','final','final-coco','rebuilt-fixed','rebuilt-coco','joins-fixed','joins-coco','rejoined-fixed','rejoined-coco','joined','full','wide','separate'):
    name='val-'+n+'/report.json'
    if (p/name).exists():
        r=json.loads((p/name).read_text())
        assert r['totals']['raw_identical_images']==(128 if n.endswith('-coco') else 21)
        assert all(v['control_raw_sha256']==v['candidate_raw_sha256'] for v in r['images'])
        assert r['engines']['control']['engine_sha256'].startswith('b7cd6ed8')
    save(name,alias='validation/'+n+'.json',compress=True)
save('long.json',compress=True)
save('long.log',compress=True)
save('direct/3-zidane-joins.json.gz')
save('endurance.json',compress=True)
save('endurance.log',compress=True)
for name in ('paired','confirm','direct'):
    d=p/name
    if not strict and not (d/'stats.json').exists():continue
    for n in ('compute.csv.gz','runs.csv','stats.json','inputs.json','results.json'):
        save(name+'/'+n,compress=n=='results.json')
    host={f.stem:float(re.search(r'Total Host Walltime: (\S+)',f.read_text()).group(1)) for f in sorted(d.glob('*.log'))}
    assert len(host)==(32 if name=='paired' else 16)
    (e/name/'host-seconds.json').write_text(json.dumps(host,indent=2)+'\n')
    results=json.loads((d/'results.json').read_text())
    for key in results['summary']:
        freq=[int(v.split(',')[1]) for run in results['runs'] if run['engine']==key for v in run['gpu_samples'] if int(v.split(',')[4])>=90]
        print(key,statistics.median(freq),round(8000/sum(t for k,t in host.items() if k.endswith('-'+key)),2))
    temps=[int(v.split(',')[0]) for run in results['runs'] for v in run['gpu_samples']]
    print(min(temps),max(temps))
for name in ['budget.json','ranking.csv','instructions.csv','regions.csv','confirm.json','direct.json','join-regions.csv']:
    save('analysis/'+name,alias=name)
with (e/'SHA256SUMS').open('w') as f:
    for x in sorted(e.rglob('*')):
        if x.is_file() and x.name!='SHA256SUMS':
            print(hashlib.sha256(x.read_bytes()).hexdigest(),x.relative_to(e),sep='  ', file=f)
