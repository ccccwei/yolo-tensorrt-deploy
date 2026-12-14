from pathlib import Path
import re
p=Path("tools/engine_plugins/projections/plugins.cu")
d=Path("artifacts/yolo26m-pipeline")
src=p.read_text()
new=(d/'lib/both.cu').read_text().replace('256, 256, 64, 256, 32, 64, 32, 2>', '256, 256, 128, 256, 64, 128, 32, 2>').replace('384, 256, 64, 256, 32, 64, 32, 2, 256>', '384, 256, 128, 256, 64, 128, 32, 2, 256>')
old_expr=re.findall('projection::invoke<[^>]+>',src)
new_expr=re.findall('projection::invoke<[^>]+>',new)
for x,y in zip(old_expr,new_expr,strict=True):
 if x==y:continue
 flag='YOLO_TUNE_EXITS' if x.startswith(('projection::invoke<384, 512','projection::invoke<192, 256')) else 'YOLO_TUNE_PYRAMID'
 print(flag,x,y)
 idx=src.index('return '+x)
 l=src.rfind('\n',0,idx)+1; r=src.index(';',idx)+1
 orig=src[l:r]
 src=src[:l]+f'#ifdef {flag}\n'+orig.replace(x,y).replace('stream,\n                                                                                     input[2]', 'stream, input[2]')+'\n#else\n'+orig+'\n#endif'+src[r:]
p.write_text(src)
