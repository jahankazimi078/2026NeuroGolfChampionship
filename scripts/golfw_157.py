"""Golf task157: the output-construction tail is computed in float32 only because a
float16 Min result (2474) is cast UP to f32 to match an f32 input Slice (71) and f32
constants (65,66,67). All values are small integer color indices (exact in f16).
Keep the tail in float16 instead:
  - Cast 2474->2475 : to=FLOAT16 (was FLOAT)
  - constants safe_name_65,66,67 -> float16
  - input Slice safe_name_71 (f32) -> add a f16 copy and reroute its consumers
This makes 2475,2476,2477,2478 and the big Concat 2479 ([1,10,10,15]) float16,
halving them (notably 2479: 6000B->3000B). Pad(output) then emits f16.
Re-verified exact via harness."""
import sys, onnx, os
from onnx import helper, TensorProto, numpy_helper
import numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0,ROOT+'/scripts')
import _golfw_score as S
from _golfw_opt import dce

src=f'{ROOT}/best_solution/runs/53646685/models/task157.onnx'
m=onnx.load(src); g=m.graph

def nout(name):
    for n in g.node:
        if name in n.output: return n

# 1) Cast 2474->2475 to f16
c=nout('safe_name_2475')
for at in c.attribute:
    if at.name=='to': at.i=TensorProto.FLOAT16

# 2) constants 65,66,67 -> f16
conv={'safe_name_65','safe_name_66','safe_name_67'}
for i in list(g.initializer):
    if i.name in conv:
        a=numpy_helper.to_array(i).astype(np.float16)
        g.initializer.remove(i)
        g.initializer.append(numpy_helper.from_array(a,i.name))

# 3) f16 copy of 71, reroute consumers (Add 2476, Concat 2479)
cast71=helper.make_node('Cast',['safe_name_71'],['sn71_f16'],to=TensorProto.FLOAT16,
                        name='sn71_f16')
# insert right after producer of 71
prod_idx=[k for k,n in enumerate(g.node) if 'safe_name_71' in n.output][0]
g.node.insert(prod_idx+1, cast71)
for n in g.node:
    if n.name=='sn71_f16': continue
    for k in range(len(n.input)):
        if n.input[k]=='safe_name_71':
            n.input[k]='sn71_f16'

# Pad output now f16
for o in g.output:
    if o.name=='output': o.type.tensor_type.elem_type=TensorProto.FLOAT16

m=dce(m); del g.value_info[:]
os.makedirs(f'{ROOT}/data/processed/golfw_c3/models',exist_ok=True)
out=f'{ROOT}/data/processed/golfw_c3/models/task157.onnx'
onnx.save(m,out)
w=S.verify(out,157)
mem,p=S.score(out,157); mem0,p0=S.score(src,157)
print(f'task157 wrong={w}  new={mem+p if mem else None} (mem={mem} p={p})  old={mem0+p0}')
