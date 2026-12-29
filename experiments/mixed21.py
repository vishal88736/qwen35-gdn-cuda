"""Static layer-level prefill precision sweep. The activation and weight group sizes must match."""
from pathlib import Path
import shutil
root=Path("experiments/.build")
d=root/'mixed21'
d.mkdir(exist_ok=True)
for f in (root/'rows20').iterdir():
    if f.suffix in ('.cu','.py'):shutil.copyfile(f,d/f.name)
p=d/'backbone.py'
s=p.read_text().replace('    row_mlp = True','    row_mlp = True\n    first_row = 12')
s=s.replace('2 if self.row_proj else 1','1',1)
s=s.replace('2 if self.row_proj else 1','2 if self.row_proj and i+1 >= self.first_row else 1')
s=s.replace('if self.row_proj else L[','if self.row_proj and i >= self.first_row else L[')
s=s.replace('2 if self.row_mlp else 1','2 if self.row_mlp and i >= self.first_row else 1')
s=s.replace('if self.row_mlp:', 'if self.row_mlp and i >= self.first_row:')
p.write_text(s)
s=Path("experiments/check20.py").read_text()
i=s.index("policies =")
j=s.index("    m._release_workspace()",i)
s=s[:i]+'''for first,mlp,proj in [(8,True,True),(12,True,True),(16,True,True),(8,False,True),(8,True,False)]:
    m.first_row=first
    margin,max6=1.,2
'''+s[j:]
s=s.replace("key=f'mlp={mlp},proj={proj}'","key=f'{first}-mlp={mlp},proj={proj}'")
(root/'mixed_eval.py').write_text(s)
