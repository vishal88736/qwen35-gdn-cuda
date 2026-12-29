"""Keep only W6 QKVZ+BA and parallel reranking on the validated stage 20 source."""
from pathlib import Path
import shutil
root=Path('experiments/.build')
d=root/'compact21'
d.mkdir(exist_ok=True)
for f in (root/'stage20/my_submission').iterdir():
    if f.suffix in ('.cu','.py'):shutil.copyfile(f,d/f.name)
q=root/'combo21'
p=d/'backbone.py'
s=(q/p.name).read_text()
original=p.read_text()
i=s.index('def _prefill_row')
j=s.index('def _refine_scale')
s=s[:i]+s[j:]
s=s.replace('    # Early blocks retain group-128 prefill. Later blocks accumulate full rows in INT32.\n    first_row = 8\n','')
lines=s.splitlines(True)
s=''.join(line for i,line in enumerate(lines) if 'if i >= self.first_row:' not in line and 'if i >= self.first_row:' not in lines[i-1])
a='    def _prefill_chunk('
b='    @torch.no_grad()\n    def prefill('
s=s[:s.index(a)]+original[original.index(a):original.index(b)]+s[s.index(b):]
assert 'first_row' not in s
s=s.replace('lm_margin = 5.5','lm_margin = 3.5')
s=s.replace('W6g128 rotated copy serves B<=8.', 'W6g128 rotated copy serves B<=2.')
p.write_text(s)
p=d/'backbone_kernels.cu'
s=(q/p.name).read_text()
i=s.index('    // Mode 2 shares')
j=s.index('    const float sc =',i)
p.write_text(s[:i]+s[j:])
