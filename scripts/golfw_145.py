"""Golf task145: 'code' is already float16 (Where chain over h8/h2/one/zero/hm1, all f16).
The graph then upcasts code->float32 (codef, 1600B), Pads float32 (code30f, 3600B), Equal w/
float32 codes. Instead Pad code (f16) directly with a f16 pad constant, Equal w/ f16 codes.
Eliminates codef (1600B) and halves code30f (3600->1800B). All code/codes values are small
integers exactly representable in float16. Saves ~3400B intermediate memory."""
import sys, onnx
from onnx import numpy_helper
import numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
src=f'{ROOT}/best_solution/runs/53646685/models/task145.onnx'
dst=f'{ROOT}/data/processed/golfw_c5/models/task145.onnx'
m=onnx.load(src); g=m.graph

# sanity: confirm 'code' producer output dtype path is float16 (Where with f16 branches)
# 1. drop the codef Cast node (output 'codef')
nodes=[n for n in g.node if n.output[0]!='codef']
del g.node[:]; g.node.extend(nodes)
# 2. Pad now reads 'code' (f16) and the float16 pad const; rewire
for n in g.node:
    if n.output[0]=='code30f':
        n.input[0]='code'      # was codef
        n.input[2]='fm1_h'     # float16 -1 pad const
    if n.output[0]=='output':  # Equal: compare f16 code30f with f16 codes
        n.input[1]='codes_h'
# 3. add float16 initializers fm1_h and codes_h; convert codes/fm1
inits={i.name:i for i in g.initializer}
codes_arr=numpy_helper.to_array(inits['codes']).astype(np.float16)
fm1_arr=numpy_helper.to_array(inits['fm1']).astype(np.float16)
g.initializer.append(numpy_helper.from_array(codes_arr,'codes_h'))
g.initializer.append(numpy_helper.from_array(fm1_arr,'fm1_h'))
# remove now-unused float32 codes/fm1 initializers to also cut params
keep=[i for i in g.initializer if i.name not in ('codes','fm1')]
del g.initializer[:]; g.initializer.extend(keep)
onnx.save(m,dst)
print('saved',dst)
