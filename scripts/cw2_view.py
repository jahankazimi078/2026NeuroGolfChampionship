import sys, json, numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
t=int(sys.argv[1]); n=int(sys.argv[2]) if len(sys.argv)>2 else 3
ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{t:03d}.json'))
def show(g):
    return '\n'.join(''.join(str(c) for c in row) for row in g)
for i,p in enumerate(ex['train'][:n]):
    print(f"--- train {i} in {np.array(p['input']).shape} -> out {np.array(p['output']).shape} ---")
    gi=np.array(p['input']); go=np.array(p['output'])
    for r in range(max(gi.shape[0],go.shape[0])):
        li = ''.join(str(c) for c in gi[r]) if r<gi.shape[0] else ''
        lo = ''.join(str(c) for c in go[r]) if r<go.shape[0] else ''
        print(f"{li:<32} | {lo}")
