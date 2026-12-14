from pathlib import Path
import gzip,json,csv,statistics,hashlib
p=Path(__file__).parent
d=Path('docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence/projections')
d.mkdir(exist_ok=True)
def archive(rel, compress=False, name=None):
    dest=d/(name or str(rel))
    dest.parent.mkdir(exist_ok=True,parents=True)
    raw=(p/rel).read_bytes()
    if not str(rel).endswith('.gz'):
        raw=raw.replace((str(Path.cwd())+'/').encode(),b'')
        if b'/home/aoi/' in raw: raise ValueError(rel)
    if compress:
        dest=Path(str(dest)+'.gz')
        raw=gzip.compress(raw,mtime=0)
    dest.write_bytes(raw)
for trial in ['paired','confirm']:
    for what in ['runs.csv','stats.json','compute.csv.gz','inputs.json','results.json','host-seconds.json']:
        archive(trial+'/'+what,what.startswith('results'))
for trial in ['long','endurance']:
    archive(trial+'.json',True)
    archive(trial+'.log',True)
    archive(trial+'-stats.json')
for tag in ('k2-inter','k13-r1','k13-exact','k25-force','graph'):
    archive(tag+'.json',tag=='k13-r1')
for v in ['old','tail']:
    for im in ('bus','zidane'):
        archive(f'{v}-{im}.csv')
        for suffix in ('tsv','tsv.copies.tsv'):
            archive(f'{v}-{im}.{suffix}',True)
        if v=='tail':
            for file in ('capture.log','counters.csv','raw.csv','status.json'):
                archive(f'ncu-{im}/'+file,file!='status.json')
for variant in ['p213','pall','psplit','pinner','pfront','pneck','pexit','ptail','rebuild']:
    tag='rebuild/optimized' if variant=='rebuild' else 'engines/'+variant
    archive(tag+'.build.json')
    archive(tag+'.layers.json',True)
    for suffix in ('','-coco'):
        f='val-'+variant+suffix+'/report.json'
        if (p/f).is_file():
            assert json.loads((p/f).read_text())['totals']['bit_differences']==0
            archive(f,True,'validation/'+variant+suffix+'.json')
for check in ('k2','k13','k25'):
    archive(f'recheck/{check}.json')
archive('selected/SHA256SUMS',name='selected.sha256')
for variant in ['p213','pall','psplit','pinner','pfront','pneck','pexit','ptail']:
    rows=list(csv.DictReader((p/(variant+'.tsv')).open(),delimiter='\t'))
    size=sum(t['request']=='1' for t in rows)
    with (d/'engines'/(variant+'.trace.csv')).open('w') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow(['k','requests','median_us','kernel'])
        for i in range(size):
            group=rows[i::size]
            assert all(t['kernel']==group[0]['kernel'] and int(t['request'])==j for j,t in enumerate(group,1))
            wr.writerow([i+1,len(group),round(statistics.median((int(t['end_ns'])-int(t['start_ns']))/1000 for t in group),4),group[0]['kernel']])
with (d/'SHA256SUMS').open('w') as f:
    for path in sorted(d.rglob('*')):
        if path.is_file() and path.name!='SHA256SUMS':
            print(hashlib.sha256(path.read_bytes()).hexdigest(),path.relative_to(d),sep='  ',file=f)
