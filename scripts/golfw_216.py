"""Golf task216 (connected-component labeling + recolor).
ScatterElements(reduction=add) requires float32, so the count chain stays f32.
Safe wins:
  - lab_flat int64[400] -> int32 (component labels are small ints; Gather/Scatter
    indices accept int32). Saves 1600B.
  - DCE unused initializers.
Re-verified exact via harness."""
import sys, onnx, os
from onnx import helper, TensorProto, numpy_helper
import numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0,ROOT+'/scripts')
import _golfw_score as S
from _golfw_opt import dce

src=f'{ROOT}/best_solution/runs/53646685/models/task216.onnx'
m=onnx.load(src); g=m.graph

def node_by_out(name):
    for n in g.node:
        if name in n.output: return n
    return None

# lab_flat int64 -> int32
cast_lab=node_by_out('lab_flat')
for at in cast_lab.attribute:
    if at.name=='to': at.i=TensorProto.INT32

m=dce(m); del g.value_info[:]
os.makedirs(f'{ROOT}/data/processed/golfw_c3/models',exist_ok=True)
out=f'{ROOT}/data/processed/golfw_c3/models/task216.onnx'
onnx.save(m,out)
w=S.verify(out,216)
mem,p=S.score(out,216); mem0,p0=S.score(src,216)
print(f'task216 wrong={w}  new={mem+p if mem else None} (mem={mem} p={p})  old={mem0+p0}')
