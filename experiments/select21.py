"""Test MLP-only and QKV-only row scaling with the fused W6 decoder."""
from pathlib import Path
p=Path('experiments/check20.py')
s=p.read_text()
i=s.index('policies =')
j=s.index('    m._release_workspace()',i)
s=s[:i]+'''for mlp,proj in [(True,False),(False,True),(False,False)]:
    margin,max6=1.,2
'''+s[j:]
s=s.replace("src=src[src.index('class Backbone:'):]", """src=src.replace('if i >= self.first_row else L[','if self.row_proj and i >= self.first_row else L[')
src=src.replace('2 if i+1 >= self.first_row','2 if self.row_proj and i+1 >= self.first_row')
src=src.replace('2 if i >= self.first_row','2 if self.row_mlp and i >= self.first_row')
src=src.replace('if i >= self.first_row:\\n                g,','if self.row_mlp and i >= self.first_row:\\n                g,')
src=src[src.index('class Backbone:'):]""")
s=s.replace("    if mlp or proj:key=", "    key=")
Path('experiments/.build/select.py').write_text(s)
