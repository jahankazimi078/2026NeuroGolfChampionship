"""Golf task205: downcast int64 index tensors to int32 + DCE.
int64 intermediates used purely as Gather indices / small arithmetic:
  cas61, cas114, cas117 (Cast 'to' int64 -> int32),
  add115, add118 (Add results, become int32 once inputs int32),
  min116, min119 (Min results int32),
and initializers ar30i (arange30), c113 (=29) -> int32.
arg53 stays (ArgMax output is int64 by spec; it is [1]=8B, leave it).
Re-verified exact via harness."""
import sys, onnx, os
from onnx import helper, TensorProto, numpy_helper
import numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0,ROOT+'/scripts')
import _golfw_score as S
from _golfw_opt import dce

src=f'{ROOT}/best_solution/runs/53646685/models/task205.onnx'
m=onnx.load(src); g=m.graph

def nout(name):
    for n in g.node:
        if name in n.output: return n

# Cast nodes that produce int64 -> make them produce int32
for tn in ['cas114','cas117']:
    nd=nout(tn)
    for at in nd.attribute:
        if at.name=='to': at.i=TensorProto.INT32

# initializers ar30i, c113 -> int32
for i in list(g.initializer):
    if i.name=='ar30i':
        g.initializer.remove(i)
        g.initializer.append(numpy_helper.from_array(np.arange(30,dtype=np.int32),'ar30i'))
    elif i.name=='c113':
        g.initializer.remove(i)
        g.initializer.append(numpy_helper.from_array(np.array(29,dtype=np.int32),'c113'))

# add115/add118 (Add int32+int32->int32), min116/min119 (Min int32) auto-follow.

m=dce(m); del g.value_info[:]
os.makedirs(f'{ROOT}/data/processed/golfw_c3/models',exist_ok=True)
out=f'{ROOT}/data/processed/golfw_c3/models/task205.onnx'
onnx.save(m,out)
w=S.verify(out,205)
mem,p=S.score(out,205); mem0,p0=S.score(src,205)
print(f'task205 wrong={w}  new={mem+p if mem else None} (mem={mem} p={p})  old={mem0+p0}')
