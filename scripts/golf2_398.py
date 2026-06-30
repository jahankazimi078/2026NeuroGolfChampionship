"""Golf task 398: eliminate the float16 Conv path used only to count nonzero cells.
Replaces:
  input_inner_f16 = Cast(input_inner_u8 -> f16)   (1,10,25,25) = 12500B
  nz_map = Conv(input_inner_f16, W_nz)            (1,1,25,25)  = 1250B  (f16)
  nz_count_f = ReduceSum(nz_map)                  scalar f16
  nz_count_i = Cast(nz_count_f -> int64)
with a uint8 reduce path:
  nzch_u8 = Slice(input_inner_u8, channels 1:10)  (1,9,25,25) uint8
  nz_mask_u8 = ReduceMax(nzch_u8, axis=1)         (1,1,25,25) uint8 (0/1 nonzero-cell mask)
  nz_mask_i32 = Cast(nz_mask_u8 -> int32)         (1,1,25,25)
  nz_count_i = ReduceSum(nz_mask_i32) -> Cast int64
Counts nonzero (channels 1..9) cells exactly the same. W_nz initializer dropped.
"""
import onnx, os
from onnx import helper, numpy_helper, TensorProto
import numpy as np

SRC = 'best_solution/runs/53566061/models/task398.onnx'
OUT = 'data/processed/golf2_398/task398.onnx'

m = onnx.load(SRC)
g = m.graph

# slice start/end for channel 0 only (axes 0,1,2,3): reuse to get background mask
ch0_start = numpy_helper.from_array(np.array([0,0,0,0], np.int64), 'nzbg_start')
ch0_end   = numpy_helper.from_array(np.array([1,1,25,25], np.int64), 'nzbg_end')

drop_inputs = {'input_inner_f16', 'nz_map', 'nz_count_f'}
nodes = []
for n in g.node:
    if n.op_type == 'Cast' and n.output[0] == 'input_inner_f16':
        continue
    if n.op_type == 'Conv' and n.output[0] == 'nz_map':
        continue
    if n.op_type == 'ReduceSum' and n.output[0] == 'nz_count_f':
        continue
    if n.op_type == 'Cast' and n.output[0] == 'nz_count_i':
        # nz_count = (#present cells over any channel) - (#background ch0 cells)
        nodes.append(helper.make_node('ReduceMax', ['input_inner_u8'], ['present_u8'],
            axes=[1], keepdims=0))                                  # (1,25,25) uint8 present mask
        nodes.append(helper.make_node('Slice',
            ['input_inner_u8', 'nzbg_start', 'nzbg_end', 'slice_axes4', 'steps4'],
            ['bg_u8']))                                             # (1,1,25,25) uint8 = ch0 mask
        nodes.append(helper.make_node('Cast', ['present_u8'], ['present_i32'],
            to=TensorProto.INT32))
        nodes.append(helper.make_node('Cast', ['bg_u8'], ['bg_i32'],
            to=TensorProto.INT32))
        nodes.append(helper.make_node('ReduceSum', ['present_i32'], ['present_cnt'],
            keepdims=0))
        nodes.append(helper.make_node('ReduceSum', ['bg_i32'], ['bg_cnt'], keepdims=0))
        nodes.append(helper.make_node('Sub', ['present_cnt', 'bg_cnt'], ['nz_count_i32']))
        nodes.append(helper.make_node('Cast', ['nz_count_i32'], ['nz_count_i'],
            to=TensorProto.INT64))
        continue
    nodes.append(n)

# Drop the now-unused W_nz initializer; keep everything else.
new_inits = [i for i in g.initializer if i.name != 'W_nz']
new_inits += [ch0_start, ch0_end]

ng = helper.make_graph(nodes, g.name, list(g.input), list(g.output), new_inits)
nm = helper.make_model(ng, opset_imports=list(m.opset_import))
nm.ir_version = m.ir_version
onnx.checker.check_model(nm, full_check=True)
os.makedirs('data/processed/golf2_398', exist_ok=True)
onnx.save(nm, OUT)
print('saved', OUT)
