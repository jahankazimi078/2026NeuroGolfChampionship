"""Golf task 187: keep the reach/flood-fill BFS loop entirely in uint8.
Original each iteration: Cast(bool->u8) + MaxPool(u8) + Greater(>0 ->bool) + And(bool).
MaxPool of a 0/1 uint8 mask is already 0/1, so the per-iteration Cast and Greater are
redundant: loop as MaxPool(u8) -> Mul(u8 by ch0 mask). One final Greater converts back to
bool for the fill logic. Saves 2 x 900B per iteration. Head (gathers/valid/edge) unchanged.
"""
import onnx, os
from onnx import helper, numpy_helper, TensorProto
import numpy as np

SRC = 'best_solution/runs/53566061/models/task187.onnx'
OUT = 'data/processed/golf2_187/task187.onnx'

m = onnx.load(SRC)
g = m.graph

# Keep nodes up to and including 'edge'; also keep reach_0 = And(ch0_b, edge).
# Drop the original reach loop (reach_u_*, reach_pool_*, reach_pool_b_*, reach_1..reach_13,
# not_reach_b) and rebuild it. Keep fill2/fill3/out* tail but rewire to new reach_13_b.

KEEP_UNTIL = set()
head = []
loop_seen = False
tail = []
# We'll collect head nodes (everything that is NOT part of the reach loop or tail-dependent
# rewiring). Identify by output names.
loop_outputs = set()
for n in g.node:
    o = n.output[0]
    if o.startswith('reach_u_') or o.startswith('reach_pool_') or \
       (o.startswith('reach_') and o not in ('reach_0',)) or o == 'not_reach_b':
        loop_outputs.add(o)

# zero_u8 scalar for Greater at the end
zero_u8 = numpy_helper.from_array(np.array(0, np.uint8), 'zero_u8_scalar')

new_nodes = []
for n in g.node:
    o = n.output[0]
    if o in loop_outputs:
        continue  # drop old loop nodes
    if o in ('fill3', 'fill2'):
        continue  # rebuilt below with new reach_13_b
    if o == 'reach_0':
        # keep reach_0 = And(ch0_b, edge) (bool), then start uint8 loop
        new_nodes.append(n)
        # ch0 as uint8 mask
        new_nodes.append(helper.make_node('Cast', ['ch0_b'], ['ch0_u8'], to=TensorProto.UINT8))
        new_nodes.append(helper.make_node('Cast', ['reach_0'], ['rch_0'], to=TensorProto.UINT8))
        prev = 'rch_0'
        for i in range(1, 14):
            pool = f'rpool_{i}'
            nxt = f'rch_{i}'
            new_nodes.append(helper.make_node('MaxPool', [prev], [pool],
                kernel_shape=[3,3], pads=[1,1,1,1], strides=[1,1]))
            new_nodes.append(helper.make_node('Mul', [pool, 'ch0_u8'], [nxt]))
            prev = nxt
        # convert final reach (uint8 0/1) back to bool
        new_nodes.append(helper.make_node('Greater', [prev, 'zero_u8_scalar'], ['reach_13_b']))
        # fill3 = ch0_b AND reach_13_b ; fill2 = ch0_b AND NOT reach_13_b
        new_nodes.append(helper.make_node('Not', ['reach_13_b'], ['not_reach_b']))
        new_nodes.append(helper.make_node('And', ['ch0_b', 'reach_13_b'], ['fill3']))
        new_nodes.append(helper.make_node('And', ['ch0_b', 'not_reach_b'], ['fill2']))
        continue
    new_nodes.append(n)

new_inits = list(g.initializer) + [zero_u8]
ng = helper.make_graph(new_nodes, g.name, list(g.input), list(g.output), new_inits)
nm = helper.make_model(ng, opset_imports=list(m.opset_import))
nm.ir_version = m.ir_version
onnx.checker.check_model(nm, full_check=True)
os.makedirs('data/processed/golf2_187', exist_ok=True)
onnx.save(nm, OUT)
print('saved', OUT)
