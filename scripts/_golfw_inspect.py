import sys, json, onnx, numpy as np
import onnxruntime as ort
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT+'/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

ITEM={1:4,2:1,3:1,4:2,5:2,6:4,7:8,9:1,10:2,11:8,12:4,13:8,16:2}
TYPENAME={1:'float32',2:'uint8',3:'int8',6:'int32',7:'int64',9:'bool',10:'float16',11:'double'}

def cost(path):
    m=onnx.load(path)
    g=m.graph
    try:
        inf=onnx.shape_inference.infer_shapes(m)
        g2=inf.graph
    except Exception as e:
        g2=g
    inputs={i.name for i in g.input}
    outputs={o.name for o in g.output}
    inits={i.name for i in g.initializer}
    vi={v.name:v for v in g2.value_info}
    mem=0; rows=[]
    for name,v in vi.items():
        if name in inputs or name in outputs or name in inits: continue
        tt=v.type.tensor_type; et=tt.elem_type
        dims=[d.dim_value if d.dim_value>0 else (d.dim_param or '?') for d in tt.shape.dim]
        nums=[d for d in dims if isinstance(d,int)]
        n=1
        for d in nums: n*=d
        it=ITEM.get(et,4); b=n*it; mem+=b
        rows.append((name,TYPENAME.get(et,et),dims,b))
    params=U.calculate_params(m)
    return mem,params,rows,g

def opsummary(g):
    from collections import Counter
    return dict(Counter(n.op_type for n in g.node))

for N in [int(x) for x in sys.argv[1:]]:
    path=f'{ROOT}/best_solution/runs/53646685/models/task{N}.onnx'
    mem,params,rows,g=cost(path)
    print(f'\n===== task{N} =====')
    print('ops:', opsummary(g))
    print('params(initializers):', params)
    print('intermediate mem est:', mem)
    print('TOTAL cost:', mem+params)
    for name,tn,dims,b in rows:
        print(f'   {name:30s} {tn:9s} {dims} -> {b}B')
