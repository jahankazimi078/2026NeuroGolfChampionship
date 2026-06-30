import sys, onnx, numpy as np, os
from onnx import helper, TensorProto as TP, numpy_helper as nh
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
nodes=[]; inits=[]
def const(name, arr, dt): inits.append(nh.from_array(np.asarray(arr,dtype=dt), name))

# rowcnt (1,10,30,1), colcnt (1,10,1,30)
nodes.append(helper.make_node('ReduceSum',['input'],['rowcnt'],axes=[3],keepdims=1))
nodes.append(helper.make_node('ReduceSum',['input'],['colcnt'],axes=[2],keepdims=1))
# modes
nodes.append(helper.make_node('ArgMax',['rowcnt'],['rowmode'],axis=1,keepdims=1))  # (1,1,30,1) int64
nodes.append(helper.make_node('ArgMax',['colcnt'],['colmode'],axis=1,keepdims=1))  # (1,1,1,30) int64
nodes.append(helper.make_node('Cast',['rowmode'],['rowmode32'],to=TP.UINT8))
nodes.append(helper.make_node('Cast',['colmode'],['colmode32'],to=TP.UINT8))
# purity
nodes.append(helper.make_node('ReduceMax',['rowcnt'],['rmax'],axes=[1],keepdims=1))  # (1,1,30,1)
nodes.append(helper.make_node('ReduceSum',['rmax'],['rpur'],keepdims=0))  # scalar
nodes.append(helper.make_node('ReduceMax',['colcnt'],['cmax'],axes=[1],keepdims=1))  # (1,1,1,30)
nodes.append(helper.make_node('ReduceSum',['cmax'],['cpur'],keepdims=0))  # scalar
nodes.append(helper.make_node('Greater',['cpur','rpur'],['vert']))  # scalar bool
# chosen idx (1,1,30,30) via Where broadcasting rowmode32(1,1,30,1) colmode32(1,1,1,30)
# need both broadcast to (1,1,30,30); Where supports numpy broadcasting in opset10? Where is opset9 with broadcast. ok.
# vert-select in uint8 (small): pre (1,1,30,30) uint8
nodes.append(helper.make_node('Where',['vert','colmode32','rowmode32'],['pre']))  # (1,1,30,30) uint8
# region mask: rowany,colany
nodes.append(helper.make_node('ReduceMax',['input'],['rowmaxch'],axes=[1,3],keepdims=1))  # (1,1,30,1)
nodes.append(helper.make_node('ReduceMax',['input'],['colmaxch'],axes=[1,2],keepdims=1))  # (1,1,1,30)
const('zerof', np.array(0,dtype=np.float32), np.float32)
nodes.append(helper.make_node('Greater',['rowmaxch','zerof'],['rowany']))  # (1,1,30,1) bool
nodes.append(helper.make_node('Greater',['colmaxch','zerof'],['colany']))  # (1,1,1,30) bool
nodes.append(helper.make_node('And',['rowany','colany'],['region']))       # (1,1,30,30) bool
# mask in uint8 (cheap), single cast to int32 only for Equal
const('c99', np.array(99,dtype=np.uint8), np.uint8)
nodes.append(helper.make_node('Where',['region','pre','c99'],['chosen_u8']))  # (1,1,30,30) uint8 (900)
nodes.append(helper.make_node('Cast',['chosen_u8'],['chosen'],to=TP.INT32))   # one int32 (3600)
const('ar10ch', np.arange(10,dtype=np.int32).reshape(1,10,1,1), np.int32)
nodes.append(helper.make_node('Equal',['chosen','ar10ch'],['output']))

g=helper.make_graph(nodes,'t359',
    [helper.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])],
    [helper.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])], inits)
m=helper.make_model(g, opset_imports=[helper.make_opsetid('',10)], ir_version=7)
outp=f'{ROOT}/data/processed/campaign_w1_d/models/task359.onnx'
os.makedirs(os.path.dirname(outp),exist_ok=True)
onnx.save(m,outp); print("saved",outp)
