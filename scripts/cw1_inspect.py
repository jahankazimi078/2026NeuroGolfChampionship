import sys, json, onnx, numpy as np
sys.path.insert(0,(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/raw/neurogolf-2026/neurogolf_utils'))
import neurogolf_utils as U

ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])

def shp(g): return [(d.dim_value if (d.HasField('dim_value')) else '?') for d in g]

for N in [int(x) for x in sys.argv[1:]]:
    ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))
    print(f"\n===== TASK {N:03d} =====")
    for split in ['train','test','arc-gen']:
        exs=ex[split]
        print(f"  {split}: {len(exs)} examples")
    # show a few example shapes
    for i,e in enumerate(ex['train'][:4]):
        inp=np.array(e['input']); out=np.array(e['output'])
        print(f"  train[{i}] in {inp.shape} out {out.shape}")
    mpath=f'{ROOT}/best_solution/runs/53711083/models/task{N:03d}.onnx'
    m=onnx.load(mpath)
    params=U.calculate_params(m)
    # estimate intermediate memory like the harness
    print(f"  current params={params}")
    print(f"  nodes: {[n.op_type for n in m.graph.node]}")
