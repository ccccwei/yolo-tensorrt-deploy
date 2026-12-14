from pathlib import Path
d=Path(__file__).parent
s=(d/'sweep.cu').read_text()
i=s.index('    case 0:')
j=s.index('    default:')
s=s[:i]+''.join(f'    case {i}: RUN(8,8,{m},{n},{o});\n' for i,(m,n,o) in enumerate([(16,32,0),(32,32,0),(32,32,4),(32,32,5),(32,32,6),(32,32,7),(32,32,8),(64,32,5),(64,32,7),(32,64,5),(32,64,7),(16,32,5),(16,32,7)]))+s[j:]
s=s.replace('#define RUN(X,Y,M,N,O) mid<Residual,X,Y,M,N,O><<<dim3(40/X,40/Y),X*Y/M*(128/N)*32,O*8192,stream>>>(x,w,skip,y); break','#define RUN(X,Y,M,N,O) {if constexpr(O>2) { static const auto err=cudaFuncSetAttribute(mid<Residual,X,Y,M,N,O>,cudaFuncAttributeMaxDynamicSharedMemorySize,O*8192);if(err!=cudaSuccess)return err; } mid<Residual,X,Y,M,N,O><<<dim3(40/X,40/Y),X*Y/M*(128/N)*32,O*8192,stream>>>(x,w,skip,y); break;}')
(d/'deep.cu').write_text(s)
