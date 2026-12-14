from pathlib import Path
p=Path(__file__).parent
s=Path('tools/engine_plugins/projections/plugins.cu').read_text()
for i,o,split in [(192,256,128),(384,512,256)]:
 s=s.replace(f'invoke<{i}, {o}, 64, 256, 32, 64, 32, 2, {split}>',f'invoke<{i}, {o}, 128, 256, 64, 128, 32, 2, {split}>')
(p/'lib/tiles.cu').write_text(s)
