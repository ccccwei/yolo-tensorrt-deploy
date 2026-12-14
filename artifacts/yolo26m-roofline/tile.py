from pathlib import Path
s=Path("narrow-v1.cu").read_text()
s=s.replace('// Four warps cover 16x8 output pixels, including a 1-pixel input halo.','''// 16x16 output pixels, 4 warps, 8x8 output pixels per warp.''')
for a,b in [('18 * 10 * 4','18 * 18 * 4'),('blockIdx.y * 8','blockIdx.y * 16'),('(warp / 2) * 4','(warp / 2) * 8'),('j < 6','j < 11'),('i < 720','i < 1296'),('uint4 add[4]','uint4 add[8]'),('int row = 0; row < 4','int row = 0; row < 8'),('acc[2][4][2]','acc[4][4][2]'),('int m = 0; m < 2','int m = 0; m < 4'),('warp * 32 * 5','warp * 64 * 5'),('int r = 0; r < 4','int r = 0; r < 8'),('dim3(10, 20)','dim3(10, 10)')]:
 assert a in s,a
 s=s.replace(a,b)
Path('tile16.cu').write_text(s)
t=s.replace('18 * 18 * 4','18 * 10 * 4').replace('blockIdx.y * 16','blockIdx.y * 8').replace('j < 11','j < 12').replace('j * 128','j * 64').replace('i < 1296','i < 720').replace('dim3(10, 10), 128','dim3(10, 20), 64')
Path('tile2.cu').write_text(t)
