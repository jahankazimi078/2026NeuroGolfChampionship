"""Golf task208 (ring/shape stamping). The final merge keeps two full-grid uint8
tensors xb_u8 and merged (9000B each) plus cv_u8. All three carry only one-hot 0/1
values, so make them bool (1B == uint8 here, no size change) -- BUT the real win is:
output thresholds >0, so a bool 'merged' can be the output directly, dropping the
trailing Greater and the separate 'output' tensor's redundancy. Actually merged and
output are distinct full tensors; fusing makes the Where write 'output' directly,
eliminating the 'merged' [1,10,30,30] intermediate (9000B) entirely.
Also downcast the 16 rt_sNN ring tensors? ConvTranspose needs float; leave them.
Re-verified exact via harness."""
import sys, onnx, os
from onnx import helper, TensorProto, numpy_helper
import numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0,ROOT+'/scripts')
import _golfw_score as S
from _golfw_opt import dce

src=f'{ROOT}/best_solution/runs/53646685/models/task208.onnx'
m=onnx.load(src); g=m.graph

def nout(name):
    for n in g.node:
        if name in n.output: return n

# Drop the trailing Greater(merged,u8zero)->output; make Where write 'output' directly.
gr=nout('output')           # Greater
where=nout('merged')        # Where
g.node.remove(gr)
# Where output -> 'output'
for k in range(len(where.output)):
    if where.output[k]=='merged': where.output[k]='output'
# output tensor dtype: Where of uint8 branches -> uint8; set graph output elem type uint8
for o in g.output:
    if o.name=='output': o.type.tensor_type.elem_type=TensorProto.UINT8

m=dce(m); del g.value_info[:]
os.makedirs(f'{ROOT}/data/processed/golfw_c3/models',exist_ok=True)
out=f'{ROOT}/data/processed/golfw_c3/models/task208.onnx'
onnx.save(m,out)
w=S.verify(out,208)
mem,p=S.score(out,208); mem0,p0=S.score(src,208)
print(f'task208 wrong={w}  new={mem+p if mem else None} (mem={mem} p={p})  old={mem0+p0}')
