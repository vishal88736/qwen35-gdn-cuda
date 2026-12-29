from pathlib import Path
import shutil,sys
dest = Path("experiments/.build")/sys.argv[1]
dest.mkdir(exist_ok=True)
for f in Path("my_submission").iterdir():
    if f.suffix in (".py",".cu"): shutil.copyfile(f,dest/f.name)
q,dn=map(int,sys.argv[2:])
p=dest/"backbone.py"
s=p.read_text()
for width,key in [(q,"proj6"),(dn,"dn6")]:
    if width==0: continue
    for line in s.splitlines():
        if f'L["{key}"] = _rotate' in line:
            indent=line[:len(line)-len(line.lstrip())]
            s=s.replace(line,indent+f'if {width} <= i < len(dims.layer_types) - {width}:\n    '+line)
    if key=="proj6":
        s=s.replace('elif B == 1:', 'elif B == 1 and "proj6" in L:')
    else:
        s=s.replace('if B == 1:\n                    dl,', 'if B == 1 and "dn6" in L:\n                    dl,')
p.write_text(s)

