from pathlib import Path
p=Path(__file__).parent
for h in [64,128]:
 s=(p/f'comb{h}.cu').read_text().split(' case 1:')[0]
 i=1
 for m,n in [(64,256),(128,256),(128,128),(64,128),(32,256),(64,512),(256,128)]:
  if n>4*h:continue
  for a,b in [(64,128),(128,64),(32,256),(128,32),(64,64)]:
   nt=m//a*(n//b)*32
   if a>m or b>n or nt<64 or nt>512 or m*n>nt*256:continue
   for stages in (2,3,4):
    if (m+n)*64*(stages-1)+max((m+h)*h*2,(m+n)*64+m*h*2)>100352:continue
    for d in (32,64):
     dm=m*h*32//nt//d
     if dm%16 or dm<16 or dm>m or dm>128:continue
     s+=f' case {i}:return funnel::launch<{h},{m},{n},{a},{b},{stages},{d}>(x,a,b,wi,w,y,st);\n'
     i+=1
 (p/f'extra{h}.cu').write_text(s+'}return -1;}\n')
 print(h,i)
