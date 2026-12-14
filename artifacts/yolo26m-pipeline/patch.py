from pathlib import Path
p=Path(__file__).parent
s=(p/'run.py').read_text().replace("        for mode in MODES:\n            differences = np.count_nonzero(read_bits(mode) != expected)",'''        ok=[]
        refused=[]
        for mode in MODES:
            try: val=read_bits(mode)
            except RuntimeError as e:
                if 'error 701' not in str(e): raise
                print(e); cuda.cudaGetLastError()
                refused.append(mode);continue
            ok.append(mode)
            differences = np.count_nonzero(val != expected)''').replace('for mode in MODES}', 'for mode in ok}').replace('return {"median_us":','return {"skip_701":refused,"median_us":').replace('{len(MODES)}','{len(medians)}')
(p/'bench.py').write_text(s)
s=s.replace('right = upload(PIXELS * (INPUTS - split))','right=upload(PIXELS*split//4); other=upload(PIXELS*split//4); temp=allocate(PIXELS*split//2); wi=upload((split//2+1)*split//2)').replace('entry(split, mode, left, right, weights, output, stream)','entry(mode,left,right,other,wi,weights,temp,output,stream)').replace('[ct.c_int, ct.c_int] + [ct.c_void_p] * 5','[ct.c_int] + [ct.c_void_p] * 8').replace('range(165)','range(70 if split==128 else 61)')
(p/'cb.py').write_text(s)
