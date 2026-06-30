"""Golf task 234: downcast the mask/count path from float16 to uint8.
input_h16 (1,10,30,30 f16 = 18000B) -> input_u8 (uint8 9000B)
m19 (1,9,30,30 f16 = 16200B) -> m19_u8 (uint8 8100B)
row_count/col_count -> uint8; Greater thresholds 0.5/1.5 -> 0/1 (integer counts).
valid -> uint8 then cast to f16 for the final Sub. Coordinate/min-max path stays f16.
Functionally identical for one-hot inputs (counts are exact small ints)."""
import onnx
from onnx import helper, numpy_helper, TensorProto
import numpy as np

SRC = 'best_solution/runs/53566061/models/task234.onnx'
OUT = 'data/processed/golf2_234/task234.onnx'

m = onnx.load(SRC)
g = m.graph

# Keep all initializers, but add uint8 thresholds; drop nothing else.
inits = {i.name: i for i in g.initializer}

# New uint8 constant initializers
u8_zero = numpy_helper.from_array(np.array(0, np.uint8), 'U8_ZERO')
u8_one = numpy_helper.from_array(np.array(1, np.uint8), 'U8_ONE')

nodes = []
for n in g.node:
    nt = n.op_type
    if nt == 'Cast' and n.output[0] == 'input_h16':
        # Cast input -> uint8 instead of f16
        nodes.append(helper.make_node('Cast', ['input'], ['input_u8'], to=TensorProto.UINT8))
        continue
    if nt == 'Slice' and n.output[0] == 'm19':
        nodes.append(helper.make_node('Slice', ['input_u8', 'st_c19', 'en_c19', 'axes_all'], ['m19_u8']))
        continue
    if nt == 'ReduceSum' and n.output[0] == 'valid':
        # valid over channel from uint8 input -> uint8, then cast to f16
        nodes.append(helper.make_node('ReduceSum', ['input_u8', 'axes_ch'], ['valid_u8'], keepdims=1))
        nodes.append(helper.make_node('Cast', ['valid_u8'], ['valid'], to=TensorProto.FLOAT16))
        continue
    if nt == 'ReduceSum' and n.output[0] == 'row_count':
        nodes.append(helper.make_node('ReduceSum', ['m19_u8', 'axis_w'], ['row_count_u8'], keepdims=1))
        continue
    if nt == 'ReduceSum' and n.output[0] == 'col_count':
        nodes.append(helper.make_node('ReduceSum', ['m19_u8', 'axis_h'], ['col_count_u8'], keepdims=1))
        continue
    if nt == 'Greater' and n.output[0] == 'row_has':
        nodes.append(helper.make_node('Greater', ['row_count_u8', 'U8_ZERO'], ['row_has']))
        continue
    if nt == 'Greater' and n.output[0] == 'col_has':
        nodes.append(helper.make_node('Greater', ['col_count_u8', 'U8_ZERO'], ['col_has']))
        continue
    if nt == 'Greater' and n.output[0] == 'row_thick':
        nodes.append(helper.make_node('Greater', ['row_count_u8', 'U8_ONE'], ['row_thick']))
        continue
    if nt == 'Greater' and n.output[0] == 'col_thick':
        nodes.append(helper.make_node('Greater', ['col_count_u8', 'U8_ONE'], ['col_thick']))
        continue
    nodes.append(n)

new_inits = list(g.initializer) + [u8_zero, u8_one]

ng = helper.make_graph(nodes, g.name, list(g.input), list(g.output), new_inits)
nm = helper.make_model(ng, opset_imports=list(m.opset_import))
nm.ir_version = m.ir_version
onnx.checker.check_model(nm, full_check=True)
import os
os.makedirs('data/processed/golf2_234', exist_ok=True)
onnx.save(nm, OUT)
print('saved', OUT)
