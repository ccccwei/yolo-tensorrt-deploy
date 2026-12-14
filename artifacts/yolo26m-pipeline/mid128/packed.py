from pathlib import Path
p=Path(__file__).parent
s=(p/'fuse_wide.py').read_text()
s=s.replace('.reshape(-1, 4, 4, 2)', '.reshape(-1, 4, 2, 2)').replace('filters[:, oc, ic].ravel()', 'filters[:, oc, ic].swapaxes(0,1).ravel()')
(p/'fuse_packed.py').write_text(s)
s=(p/'direct.cu').read_text()
s=s.replace('step%Stages','step%(Stages?Stages:1)').replace('tap*4+block','step')
s=s.replace('const int wi=Order%4==2?(warp%2+warp/8*2):Order%4==1?warp%(64/M):warp/(128/N);', 'const int wi=Order%2==1?warp%(64/M):warp/(128/N);')
s=s.replace('const int wn=(Order%4==2?(warp/2)%4:Order%4==1?warp/(64/M):warp%(128/N))*N;', 'const int wn=(Order%2==1?warp/(64/M):warp%(128/N))*N;')
s=s.replace('constexpr int U=Order>=4?9:36;','constexpr int U=Order>=8?3:Order>=6?12:Order>=4?18:Order>=2?9:36;')
s=s.replace('auto idx=(base+r*640)*2+(wn/16)%2;', 'auto idx=((y0+wy+4*0+r)*40+x0+row)*32+wn/4+col;')
i=s.index('    case 0:')
j=s.index('    default:')
s=s[:i]+''.join(f'    case {i}: RUN(8,8,{m},16,{o});\n' for i,(m,o) in enumerate([(32,1),(32,3),(32,5),(32,7),(32,9),(32,0),(32,2),(64,1),(64,3),(64,5),(64,7)]))+s[j:]
(p/'packed.cu').write_text(s)
(p/'packedbench.py').write_text((p/'bench.py').read_text().replace('fuse_wide','fuse_packed'))
