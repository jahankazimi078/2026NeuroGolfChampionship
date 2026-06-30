import sys,json,onnx,numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[2])
sys.path.insert(0,f'{ROOT}/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

def cost_of(path):
    m=onnx.load(path)
    params=U.calculate_params(m)
    # estimate intermediate memory like the harness
    try:
        mem=U.calculate_memory(m)
    except Exception as e:
        mem=('ERR',str(e))
    return params, mem

for n in [362,359,42,206,310]:
    p=f'{ROOT}/best_solution/runs/53711083/models/task{n:03d}.onnx'
    params,mem=cost_of(p)
    print(f'task{n:03d}: params={params} mem={mem}')
    ex=json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{n:03d}.json'))
    for split in ['train','test','arc-gen']:
        s=ex[split]
        shapes=[(np.array(e['input']).shape,np.array(e['output']).shape) for e in s]
        print(f'  {split}: {len(s)} ex, shapes(in->out) sample: {shapes[:3]}')
