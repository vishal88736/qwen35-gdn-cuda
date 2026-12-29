"""Freeze new teacher continuations before candidate testing. No network."""
import json, torch
from pathlib import Path
from gdnbench import load_dims,baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights
from gdnbench.e2e_bench import make_test_set
dest=Path('experiments/heldout32.json')
assert not dest.exists()
tokens=json.loads(Path('data/eval_tokens.json').read_text())['token_ids']
seed=321907
g=torch.Generator(device='cuda').manual_seed(seed)
ref=SlotBackbone(load_weights(),load_dims(),baseline_slots())
rows=make_test_set([tokens],[(1,t,1) for t in (64,192,384,512)],seed=seed)['batches']
def grams(seq):
    return {tuple(seq[i:i+16]) for i in range(len(seq)-15)}
seen=grams(tokens)
for b in json.loads(Path("data/dev_test_set.json").read_text())["batches"]:
    for p,c in zip(b['prompt'],b['continuation']): seen.update(grams(p+c))
with torch.no_grad():
    for row in rows:
        p=torch.tensor(row['prompt'],device='cuda')
        y=ref.prefill(p,p.size(1)+256)
        ids=[]
        for i in range(256):
            scores,idx=y[:,:150000].float().topk(50)
            j=torch.multinomial((scores/0.95).softmax(-1),1,generator=g)
            token=idx.gather(1,j).flatten()
            ids.append(token)
            y=ref.decode(token)
        c=torch.cat(ids).tolist()
        row['continuation']=[c]
        row['overlap16']=len(grams(c)&seen)
        print(p.size(1),row['overlap16'],len(grams(c)),flush=True)
        seen.update(grams(c))
dest.write_text(json.dumps(dict(seed=seed,batches=rows),indent=1))

