from pathlib import Path
p=Path(__file__).parent
s=(p/'start.cu').read_text()+(p/'kernel.cuh').read_text().split('template<bool Residual>\nint run')[0]
t=Path('tools/engine_plugins/narrow.cu').read_text()
t=t[t.index('class Narrow '):]
t=t.replace("Narrow","Mid").replace("yolo_narrow","yolo_mid").replace("d.d[1] == 32 && d.d[2] == 160 && d.d[3] == 160","d.d[1] == 64 && d.d[2] == 80 && d.d[3] == 80").replace('9248','36928').replace("narrow<false><<<dim3(10, 20), 128","mid<false,16,16,32,32,1><<<dim3(5,5),512").replace("narrow<true><<<dim3(10, 20), 128","mid<true,16,8,32,32,1><<<dim3(5,10),256")
s=s.replace('int N,int Order>','int N>').replace('int tap=Order==0? step/2: step%9, block=Order==0? step%2:step/9;', '''// The original tactic reduces all nine taps of the first 32
        // channels before moving on to the last 32 channels.
        int tap=step%9, block=step/9;''')
t=t.replace(',32,32,1>',',32,32>')
(p/'mid.cu').write_text(s+'\n'+t)
