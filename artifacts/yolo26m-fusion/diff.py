import csv,statistics,difflib,sys
from pathlib import Path
def read(tag):
    rows=list(csv.DictReader(Path(__file__).with_name(tag+'.tsv').open(),delimiter='\t'))
    size=sum(x['request']=='1' for x in rows)
    def t(i):
        return statistics.median((int(r['end_ns'])-int(r['start_ns']))/1000 for r in rows[i-1::size])
    return [r['kernel'] for r in rows[:size]],[t(i) for i in range(1,size+1)]
old,a=read(sys.argv[1]);new,b=read(sys.argv[2])
print(len(a),len(b),'sums',round(sum(a),1),round(sum(b),1))
for op,i,j,k,n in difflib.SequenceMatcher(a=old,b=new,autojunk=False).get_opcodes():
    if op=='equal':continue
    print(i+1,j,'->',k+1,n,'time',round(sum(a[i:j]),2),'->',round(sum(b[k:n]),2),round(sum(a[i:j])-sum(b[k:n]),2),'new',','.join(str(round(x,1)) for x in b[k:n])[:110])
