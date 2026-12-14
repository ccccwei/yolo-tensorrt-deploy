from pathlib import Path
old = Path('tools/engine_plugins/qkv_pack.cu').read_text()
head = old[:old.index('// One 32')]
tail = old[old.index('class QkvPack final'):]
tail = tail.replace('QkvPack','Softmax400').replace('return 4;', 'return 1;').replace('index >= 4','index >= 1')
tail = tail.replace('outs == 4 && pos >= 0 && pos < 5 && validTensor(pos, desc[pos])','outs == 1 && pos >= 0 && pos < 2 && validTensor(desc[pos])')
tail = tail.replace('shapes[index + 1][i]', 'shape[i]')
tail = tail[:tail.index('        if (!validTensor')] + '''        if (!validTensor(in[0]) || !validTensor(out[0])) return 1;
        soft<<<200, 256, 0, stream>>>(static_cast<const half*>(input[0]), static_cast<half*>(output[0]));
''' + tail[tail.index('        return cudaPeek'):]
shape = '''
constexpr int shape[] = {1,4,400,400};
bool validTensor(const PluginTensorDesc& t) {
    if (t.type != DataType::kHALF || t.format != TensorFormat::kLINEAR || t.dims.nbDims != 4) return false;
    for (int i=0; i<4; ++i) if (t.dims.d[i] != shape[i]) return false;
    return true;
}
'''
d=Path(__file__).parent
s=(head+(d/'kernel.cuh').read_text()+shape+tail).replace('yolo_attention','yolo_softmax').replace('YoloQkvPackHWC8','YoloSoftmax400')
(d/'soft.cu').write_text(s)
