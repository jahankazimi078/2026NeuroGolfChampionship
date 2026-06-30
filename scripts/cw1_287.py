"""task287: restore 4-fold (LR & TB) mirror symmetry on a 16x16 grid; color 4 is an
overlay-noise color. Rule: output[r,c] = the unique non-4 value among the 4 mirror
positions (r,c),(r,W-1-c),(H-1-r,c),(H-1-r,W-1-c). Since the latent grid is 4-fold
symmetric, all non-4 mirrors agree -> map 4->sentinel(99) and take elementwise Min
over the 4 mirror grids.

Index-based: a 1x1 channel Conv collapses the one-hot to a (1,1,30,30) COLOR grid
(no int64 ArgMax); slice the 16x16 region; flips via Slice(step=-1); Min over the 4
mirrors; build the (1,10,16,16) one-hot and Pad to the free output. Eliminated: the
(1,10,30,30) one-hot float intermediates the current model materialized.
"""
import sys,onnx,numpy as np
from onnx import helper,TensorProto as TP,numpy_helper as nh
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
H=W=16
def k(name,arr,dt): return nh.from_array(np.array(arr,dtype=dt),name=name)
inits=[]; nodes=[]

# 1-channel color grid via 1x1 channel Conv
inits.append(k('cw',np.arange(10,dtype=np.float32).reshape(1,10,1,1),np.float32))
nodes.append(helper.make_node('Conv',['input','cw'],['colorf']))   # (1,1,30,30) float
# slice 16x16 region
inits.append(k('s0',[0,0],np.int64)); inits.append(k('e0',[H,W],np.int64)); inits.append(k('ax23',[2,3],np.int64))
nodes.append(helper.make_node('Slice',['colorf','s0','e0','ax23'],['g0']))  # (1,1,16,16) float
# flips
inits.append(k('ax3',[3],np.int64)); inits.append(k('c_s',[W-1],np.int64)); inits.append(k('c_e',[-(W+1)],np.int64)); inits.append(k('c_st',[-1],np.int64))
nodes.append(helper.make_node('Slice',['g0','c_s','c_e','ax3','c_st'],['g1']))  # reverse cols
inits.append(k('ax2',[2],np.int64)); inits.append(k('r_s',[H-1],np.int64)); inits.append(k('r_e',[-(H+1)],np.int64)); inits.append(k('r_st',[-1],np.int64))
nodes.append(helper.make_node('Slice',['g0','r_s','r_e','ax2','r_st'],['g2']))  # reverse rows
inits.append(k('rs',[H-1,W-1],np.int64)); inits.append(k('re',[-(H+1),-(W+1)],np.int64)); inits.append(k('stepm1',[-1,-1],np.int64))
nodes.append(helper.make_node('Slice',['g0','rs','re','ax23','stepm1'],['g3']))  # reverse both
# map 4 -> 99 in each, then Min
inits.append(k('four',4,np.int32)); inits.append(k('sentf',99.0,np.float32))
for src in ['g0','g1','g2','g3']:
    nodes.append(helper.make_node('Cast',[src],[src+'_i'],to=TP.INT32))
    nodes.append(helper.make_node('Equal',[src+'_i','four'],[src+'_is4']))
    nodes.append(helper.make_node('Where',[src+'_is4','sentf',src],[src+'_m']))
nodes.append(helper.make_node('Min',['g0_m','g1_m','g2_m','g3_m'],['idxf']))  # (1,1,16,16) float
# pad the 1-channel index grid to 30x30 (sentinel 10 -> empty), then Equal->one-hot
nodes.append(helper.make_node('Pad',['idxf'],['idx30f'],mode='constant',
                              pads=[0,0,0,0, 0,0,30-H,30-W],value=10.0))  # (1,1,30,30)
nodes.append(helper.make_node('Cast',['idx30f'],['idx30'],to=TP.INT32))
inits.append(k('rng',np.arange(10,dtype=np.int32).reshape(1,10,1,1),np.int32))
nodes.append(helper.make_node('Equal',['idx30','rng'],['output']))  # (1,10,30,30) bool, free

gin=helper.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])
gout=helper.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])
graph=helper.make_graph(nodes,'t287',[gin],[gout],inits)
model=helper.make_model(graph,opset_imports=[helper.make_operatorsetid('',10)])
model.ir_version=7
outp=f'{ROOT}/data/processed/campaign_w1_c/models/task287.onnx'
onnx.save(model,outp); print("saved",outp)
