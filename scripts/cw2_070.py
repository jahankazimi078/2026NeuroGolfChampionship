import sys, numpy as np, onnx
from onnx import helper as h, TensorProto as TP, numpy_helper as nh
sys.path.insert(0,(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/scripts'))
import cw2_C_cost as C

OUT=f'{C.ROOT}/data/processed/campaign_w2_C/models/task070.onnx'

def u8(name,val): return nh.from_array(np.array(val,np.uint8),name)
def i64(name,val): return nh.from_array(np.array(val,np.int64),name)
def f32(name,val): return nh.from_array(np.array(val,np.float32),name)

nodes=[]; inits=[]
# collapse one-hot -> (color+1) grid float (1,1,30,30): padded->0, color c -> c+1.
# This single Conv gives BOTH the color grid AND the real-cell mask (cg>0), avoiding a 2nd float reduce.
w=np.arange(1,11,dtype=np.float32).reshape(1,10,1,1)
inits.append(nh.from_array(w,'cw'))
nodes.append(h.make_node('Conv',['input','cw'],['cg_f'],kernel_shape=[1,1]))
nodes.append(h.make_node('Cast',['cg_f'],['cg'],to=TP.UINT8))  # uint8 (color+1) grid (900)

# in offset space: color1 -> 2, color8 -> 9, color3 (output) -> 4, padded -> 0
inits.append(u8('c8',9)); inits.append(u8('c1',2)); inits.append(u8('c3',4))
nodes.append(h.make_node('Equal',['cg','c8'],['is8']))   # bool 900
nodes.append(h.make_node('Equal',['cg','c1'],['is1']))   # bool 900
# padded cells: cg==0 -> offset rng[1..10] all-False -> output all-zero there (correct). No realmask needed.
# row/col presence of 8: ReduceMax on uint8 full grid (cheap 900), then cast small result to int32
nodes.append(h.make_node('Cast',['is8'],['is8u'],to=TP.UINT8))  # 900
nodes.append(h.make_node('ReduceMax',['is8u'],['rowpu'],axes=[3],keepdims=1))  # (1,1,30,1) uint8 30
nodes.append(h.make_node('ReduceMax',['is8u'],['colpu'],axes=[2],keepdims=1))  # (1,1,1,30) uint8 30
nodes.append(h.make_node('Cast',['rowpu'],['rowp'],to=TP.INT32))  # 120
nodes.append(h.make_node('Cast',['colpu'],['colp'],to=TP.INT32))  # 120
inits.append(i64('axR',2)); inits.append(i64('axC',3))
nodes.append(h.make_node('CumSum',['rowp','axR'],['rf']))               # forward (1,1,30,1)
nodes.append(h.make_node('CumSum',['rowp','axR'],['rr'],reverse=1))     # reverse
nodes.append(h.make_node('CumSum',['colp','axC'],['cf']))
nodes.append(h.make_node('CumSum',['colp','axC'],['cr'],reverse=1))
inits.append(nh.from_array(np.array(0,np.int32),'z'))
nodes.append(h.make_node('Greater',['rf','z'],['rfb']))   # bool (1,1,30,1)
nodes.append(h.make_node('Greater',['rr','z'],['rrb']))
nodes.append(h.make_node('Greater',['cf','z'],['cfb']))
nodes.append(h.make_node('Greater',['cr','z'],['crb']))
nodes.append(h.make_node('And',['rfb','rrb'],['rspan']))  # (1,1,30,1) bool
nodes.append(h.make_node('And',['cfb','crb'],['cspan']))  # (1,1,1,30) bool
nodes.append(h.make_node('And',['rspan','cspan'],['box']))  # broadcast (1,1,30,30) bool 900
# hit = box & is1
nodes.append(h.make_node('And',['box','is1'],['hit']))    # 900
# result (offset) color grid: where hit -> 4 (color3+1) else cg
nodes.append(h.make_node('Where',['hit','c3','cg'],['M']))  # uint8 900
# padded cells already 0 in cg; Equal with offset range [1..10] gives all-False there (channel0 stays 0).
rng=np.arange(1,11,dtype=np.uint8).reshape(1,10,1,1)
inits.append(nh.from_array(rng,'rng'))
nodes.append(h.make_node('Equal',['M','rng'],['output']))    # (1,10,30,30) bool -> FREE

inp=h.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])
out=h.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])
g=h.make_graph(nodes,'t070',[inp],[out],inits)
m=h.make_model(g,opset_imports=[h.make_operatorsetid("",13)])
m.ir_version=7
onnx.save(m,OUT)
print('saved')
w,mem,params=C.score_path(OUT,C.load(70))
print(f'task070 NEW wrong={w} mem={mem} params={params} cost={mem+params} pts={C.points(mem,params):.3f}')
