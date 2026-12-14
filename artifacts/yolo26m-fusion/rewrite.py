from pathlib import Path
p=Path('tools/engine_plugins/fuse_projections.py')
s=Path('artifacts/yolo26m-fusion/fuse.before').read_text()
s=s.replace('exit16=False):','exit16=False,\n            blocks=(), entry4=False, up40=False, join19=False, exits=()):')
s=s.replace('    if split13 and 13 not in layers:', '''    if (set(blocks) - {4,6,13,19} or set(exits) - {4,6,13,19}
            or len(set(blocks))!=len(blocks) or len(set(exits))!=len(exits)):
        raise ValueError("Expected unique block indices 4, 6, 13, or 19")
    if 4 in exits and 25 not in layers:
        raise ValueError("Block 4 exit requires K25")
    if split13 and 13 not in layers:''')
s=s.replace('        projection(SHAPES[k], branches)', '''        if k==25 and 4 in exits:
            branches=exit_branches("/model.4/",256)
        projection(SHAPES[k], branches)''')
i=s.index('    if neck:')
j=s.index('    if tail:',i)
v=s[i:j]
v=v.replace('    if neck:', '''    def upsample(idx, coarse_id, skip_id, side, channels):
        resize_prefix = f"/model.{idx}/"''')
v=v.replace('nodes["/model.14/Resize"], nodes["/model.14/Constant"]','nodes[resize_prefix+"Resize"], nodes[resize_prefix+"Constant"]')
v=v.replace('nodes["/model.13/cv2/act/Mul"]','nodes[f"/model.{coarse_id}/cv2/act/Mul"]').replace('nodes["/model.4/cv2/act/Mul"]','nodes[f"/model.{skip_id}/cv2/act/Mul"]')
v=v.replace('at model.14")','at " + resize_prefix)').replace('[1, 512, 40, 40]', '[1, 512, side//2, side//2]')
v=v.replace('prefix = "/model.16/cv1/"','prefix = f"/model.{idx+2}/cv1/"').replace('prefix, 80, 1024, 256','prefix, side, 1024, channels').replace('split("/model.15/Concat"','split(f"/model.{idx+1}/Concat"').replace('size=80','size=side')
s=s[:i]+v+'''
    if neck:
        upsample(14, 13, 4, 80, 256)
    if up40:
        upsample(11, 10, 6, 40, 512)
    if join19:
        inputs = [nodes[f"/model.{n}/act/Mul"].output[0] for n in ("17", "13/cv2")]
        projection(("/model.19/cv1/", 40, 768, 512, 1, 1), ("/model.18/Concat", inputs, (256,512)))
    if entry4:
        projection(("/model.4/cv1/", 80, 256, 256, 1, 1))
    for idx in sorted(blocks):
        block = f"/model.{idx}/"
        last = nodes[block+"m.0/m/m.1/Add"]
        if last.domain or last.op_type != "Add":
            raise ValueError(f"Expected residual Add at {block}")
        fuse_inner(block, 80 if idx == 4 else 40, 256 if idx == 4 else 512, last)
    for idx in sorted(set(exits) - {4}):
        block = f"/model.{idx}/"
        projection((block+"cv2/", 40, 768, 512, 1, 1), exit_branches(block, 512))
'''+s[j:]
s=s.replace('    args = p.parse_args()', '''    p.add_argument("--blocks", nargs="+", type=int, choices=(4,6,13,19), default=[],
                   help="Replace both widened projections and the inner join")
    p.add_argument("--exits", nargs="+", type=int, choices=(4,6,13,19), default=[],
                   help="Read two separate inputs in the exit projection")
    p.add_argument("--up40", action="store_true", help="Reuse low-resolution partial sums at model.11")
    p.add_argument("--join19", action="store_true", help="Read model.17 and model.13 directly at model.19")
    p.add_argument("--entry4", action="store_true", help="Project the 80x80 feature at model.4/cv1")
    args = p.parse_args()''')
s=s.replace('args.tail, args.exit16).SerializeToString()', 'args.tail, args.exit16, args.blocks, args.entry4, args.up40, args.join19, args.exits).SerializeToString()')
p.write_text(s)
