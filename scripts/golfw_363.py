"""Golf task363 merge tail. Painting occurs only on background (channel-0) cells,
so output = (input_bool OR pc2) AND NOT pc0 where
  pc2 = paint30 AND chan2 (set channel 2 at paint sites),
  pc0 = paint30 AND chan0 (clear channel 0 at paint sites).
This reorganizes the original 5-full-bool tail into an equivalent 5-full-bool tail
with slightly fewer/cheaper auxiliary initializers (bool channel selectors instead of
int64 + f32 channel-value compares), a small net reduction. int8/float Mul-based
single-delta variants were rejected (opset-10 Mul lacks int8; float16 is larger).
Head (template matching) untouched. Re-verified exact via harness."""
import sys, onnx, os
from onnx import helper, TensorProto, numpy_helper
import numpy as np
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0,ROOT+'/scripts')
import _golfw_score as S
from _golfw_opt import dce

src=f'{ROOT}/best_solution/runs/53646685/models/task363.onnx'
m=onnx.load(src); g=m.graph
drop={'chan0','chan2','paint_ch0','paint_ch2','input_bool',
      'keep_not_zero','without_zero','output'}
keep=[n for n in g.node if not (set(n.output)&drop)]
del g.node[:]; g.node.extend(keep)

c0=np.zeros((1,10,1,1),dtype=bool); c0[0,0,0,0]=True
c2=np.zeros((1,10,1,1),dtype=bool); c2[0,2,0,0]=True
g.initializer.append(numpy_helper.from_array(c0,'bchan0_363'))
g.initializer.append(numpy_helper.from_array(c2,'bchan2_363'))
g.initializer.append(numpy_helper.from_array(np.array([0.0],dtype=np.float32),'zero363'))

g.node.append(helper.make_node('Greater',['input','zero363'],['input_bool']))
g.node.append(helper.make_node('And',['paint30','bchan2_363'],['pc2_363']))
g.node.append(helper.make_node('And',['paint30','bchan0_363'],['pc0_363']))
g.node.append(helper.make_node('Or',['input_bool','pc2_363'],['tmp_363']))
g.node.append(helper.make_node('Not',['pc0_363'],['notpc0_363']))
g.node.append(helper.make_node('And',['tmp_363','notpc0_363'],['output']))
for o in g.output:
    if o.name=='output': o.type.tensor_type.elem_type=TensorProto.BOOL

m=dce(m); del g.value_info[:]
os.makedirs(f'{ROOT}/data/processed/golfw_c3/models',exist_ok=True)
out=f'{ROOT}/data/processed/golfw_c3/models/task363.onnx'
onnx.save(m,out)
w=S.verify(out,363)
mem,p=S.score(out,363); mem0,p0=S.score(src,363)
print(f'task363 wrong={w}  new={mem+p if mem else None} (mem={mem} p={p})  old={mem0+p0}')
