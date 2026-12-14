import csv,sys
from pathlib import Path
from statistics import median
def times(p):
 rows=list(csv.DictReader(open(p),delimiter='\t'))
 size=len(rows)//64
 out=[None]
 for i in range(size):
  r=rows[i]
  out.append((r['kernel'], median(int(y['end_ns'])-int(y['start_ns']) for y in rows[i::size])/1000))
 return out
if __name__=='__main__':
 for label in sys.argv[1:]:
  t=times(Path(__file__).parent/(label+'.tsv'))
  print(label,len(t)-1,round(sum(x[1] for x in t[1:]),2))
  print(' '.join(f'{i}:{v[0][:7]}:{v[1]:.1f}' for i,v in enumerate(t) if i>0 and (i<29 or 43<=i<71 or 82<=i<=110)))
