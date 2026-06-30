"""Golf task170: downcast int32 pipeline (keyf,pattf and weights Wfirst/Wlast) to float16.
Both keyf/pattf are (1,1,30,30) int32 (3600B each). They come from a bool Cast (vals 0/1),
ReduceMax keeps 0/1, Mul with Wfirst/Wlast (vals 1-30) -> max 30 fits uint8. ArgMax on uint8
is fine. ReduceMax in opset10 does not support int16, so use float16 (1800B saved per tensor)."""
import sys, onnx
from onnx import numpy_helper, helper
import numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
src=f'{ROOT}/best_solution/runs/53646685/models/task170.onnx'
dst=f'{ROOT}/data/processed/golfw_c5/models/task170.onnx'
m=onnx.load(src)
g=m.graph
# 1. Cast keyf, pattf: to=6 (int32) -> to=5 (int16)
for n in g.node:
    if n.output[0] in ('keyf','pattf'):
        for a in n.attribute:
            if a.name=="to": a.i=10
# 2. Convert Wfirst, Wlast initializers int32 -> int16
new_inits=[]
for ini in g.initializer:
    if ini.name in ('Wfirst','Wlast'):
        arr=numpy_helper.to_array(ini).astype(np.float16)
        new_inits.append(numpy_helper.from_array(arr, ini.name))
    else:
        new_inits.append(ini)
del g.initializer[:]
g.initializer.extend(new_inits)
onnx.save(m,dst)
print('saved',dst)
