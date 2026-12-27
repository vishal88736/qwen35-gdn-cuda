from pathlib import Path
import shutil,sys
root=Path("experiments/.build/s32")
tag=sys.argv[1]
dest=root/tag
dest.mkdir(exist_ok=True)
for f in (root/"base").iterdir():
    if f.suffix in (".py",".cu"): shutil.copyfile(f,dest/f.name)
p=dest/"backbone.py"
s=p.read_text()
def sub(x,y,n=1):
    global s
    assert s.count(x)==n,(x,s.count(x))
    s=s.replace(x,y)
if tag in ("w4","batch4"):
    sub('        self.layers = []','        self.lm4, self.sc4 = _rotate_and_quantize_w4_g64(embed,h128)\n        self.layers = []')
if tag=="w4":
    sub('        elif B <= 2:\n            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf)', '''        elif B == 1:
            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), "fwht")
            _check(_w4_lib.w4g64_lm_gemv_launch(ptr(self.lm_x_rot),ptr(self.lm4),ptr(self.sc4),ptr(self.decode_logits_buf),ctypes.c_int(B),ctypes.c_int(d.vocab),s),"w4")
            lm_margin=16.0
        elif B <= 2:
            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf)''')

p.write_text(s)
