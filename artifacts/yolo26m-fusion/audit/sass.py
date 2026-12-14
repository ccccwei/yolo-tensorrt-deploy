import csv,re,math,difflib,statistics,collections,pathlib
p=pathlib.Path(__file__).resolve().parents[1]
def rows(fn):
 with (p/(fn+'.tsv')).open() as f:
  data=list(csv.DictReader(f,delimiter='\t'))
 size=sum(x['request']=='1' for x in data)
 keys=['kernel','grid_x','grid_y','grid_z','block_x','block_y','block_z','registers_per_thread','static_shared_bytes','dynamic_shared_bytes']
 sig=[tuple(r[k] for k in keys) for r in data]
 assert sig[:size]*64==sig
 return sig[:size]
old,new=rows('previous-bus'),rows('fused-bus')
assert rows('previous-zidane')==old and rows('fused-zidane')==new
parts=re.split(r'\s*Function : (\S+)\n',(p/'tuned.sass').read_text())
code=dict(zip(parts[1::2],parts[2::2]))
ops=difflib.SequenceMatcher(a=old,b=new,autojunk=False).get_opcodes()
data={}
for op,a,b,c,d in ops:
 if op=='equal':continue
 print(a+1,b,'->',c+1,d)
 for j in range(c,d):
  r=new[j]
  if r[0] in code:
   data.setdefault(r[0],[]).append(j+1)
  else: print("unmatched",j+1,r[0][:30])
for k,ids in data.items():
 lines=[t.split(';')[0].split("*/")[-1].strip() for t in code[k].splitlines() if '/*' in t and ';' in t and '*/' in t]
 stop=lines.index('EXIT') if 'EXIT' in lines else len(lines)
 bra=[(i,t) for i,t in enumerate(lines[:stop]) if 'BRA' in t or 'EXIT' in t or 'CALL' in t]
 counts=collections.Counter(x.split()[0] for x in lines if 'HMMA' in x)
 instr=sum(counts.values())
 _,*res=new[ids[0]-1]
 print(ids,'grid/block/reg/stat/dyn',' '.join(res), 'HMMA',dict(counts),'mmas', math.prod(int(x) for x in res[:6])//32*instr, 'branches',bra[:8],'stop',stop, 'hmmaAfter',sum(1 for x in lines[stop:] if 'HMMA' in x))
print('branch details')
for k,ids in data.items():
 lines=[t.split(';')[0].split("*/")[-1].strip() for t in code[k].splitlines() if '/*' in t and ';' in t and '*/' in t]
 stop=lines.index("EXIT")
 bra=[(i,t) for i,t in enumerate(lines[:stop]) if 'BRA' in t or 'EXIT' in t or 'CALL' in t]
 if bra:print(ids,bra,'HMMA first',next((i for i,t in enumerate(lines) if 'HMMA' in t),'none'))
