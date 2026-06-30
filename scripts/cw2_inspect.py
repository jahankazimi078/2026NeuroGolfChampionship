import sys, json, onnx, numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

def grids_summary(ex):
    out=[]
    for split in ['train','test','arc-gen']:
        for p in ex.get(split,[]):
            i=np.array(p['input']); o=np.array(p['output'])
            out.append((split,i.shape,o.shape))
    return out

for t in [int(x) for x in sys.argv[1:]]:
    ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{t:03d}.json'))
    path=f'{ROOT}/best_solution/runs/53711083/models/task{t:03d}.onnx'
    m=onnx.load(path)
    params=U.calculate_params(m)
    # intermediate mem: sum over value_info+output? Use the utils memory accounting
    print(f"\n===== TASK {t} =====")
    print("params(calculate_params):", params)
    s=grids_summary(ex)
    ncount={}
    for split,ish,osh in s:
        ncount.setdefault(split,[]).append((ish,osh))
    for split in ['train','test','arc-gen']:
        items=ncount.get(split,[])
        print(f"  {split}: n={len(items)} shapes={items[:4]}{'...' if len(items)>4 else ''}")
    # node types
    nt={}
    for n in m.graph.node:
        nt[n.op_type]=nt.get(n.op_type,0)+1
    print("  nodes:", nt)
