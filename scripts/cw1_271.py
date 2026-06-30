"""Task 271: among 3x3 fully-nonzero blocks in a 9x9 grid, output the block with
the most color-1 cells (tie-break: prefer fully-nonzero windows). Output colors
are always {1,8}, so the block is fully determined by the color-1 mask.
Conv-free of the 10-channel region: slice ONLY channel 1 (is1) and channel 0
(empty) -> (1,1,9,9) masks (324B each), 3x3 sliding sums via a 1-ch Conv,
score=ones+100*(fully-nonzero), ArgMax -> (r,c), gather the 3x3 is1 sub-block,
emit output with channel1=is1block, channel8=1-is1block.
Eliminates the 3240B 10-channel region slice the current model materialized."""
import sys, numpy as np, onnx
from onnx import helper, TensorProto as TP
sys.path.insert(0,'scripts'); import cw1_h_lib as L

ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
OUT=f'{ROOT}/data/processed/campaign_w1_h/models/task271.onnx'

nodes=[]; inits=[]
def ci(name, arr, dtype=TP.INT64):
    a=np.asarray(arr); inits.append(helper.make_tensor(name, dtype, list(a.shape), a.ravel().tolist()))

ci('ax0123',[0,1,2,3]); ci('ax01',[0,1])
# is1 = channel 1 region (1,1,9,9); emp = channel 0 region
ci('c1_st',[0,1,0,0]); ci('c1_en',[1,2,9,9])
nodes.append(helper.make_node('Slice',['input','c1_st','c1_en','ax0123'],['is1']))   # (1,1,9,9)
ci('c0_st',[0,0,0,0]); ci('c0_en',[1,1,9,9])
nodes.append(helper.make_node('Slice',['input','c0_st','c0_en','ax0123'],['emp']))
ci('onef',np.ones((1,1,9,9),dtype=np.float32),TP.FLOAT)
nodes.append(helper.make_node('Sub',['onef','emp'],['nz']))                            # (1,1,9,9)

# 3x3 sliding sums via Conv (single channel ones kernel)
inits.append(helper.make_tensor('W',TP.FLOAT,[1,1,3,3],np.ones(9,dtype=np.float32)))
nodes.append(helper.make_node('Conv',['is1','W'],['Sones'],kernel_shape=[3,3]))  # (1,1,7,7)
nodes.append(helper.make_node('Conv',['nz','W'],['Snz'],kernel_shape=[3,3]))     # (1,1,7,7)
# score = Sones + 100*(Snz>8.5)
ci('thr',8.5,TP.FLOAT)
nodes.append(helper.make_node('Greater',['Snz','thr'],['nz9b']))
nodes.append(helper.make_node('Cast',['nz9b'],['nz9'],to=TP.FLOAT))
ci('hund',100.0,TP.FLOAT)
nodes.append(helper.make_node('Mul',['nz9','hund'],['bonus']))
nodes.append(helper.make_node('Add',['Sones','bonus'],['score']))  # (1,1,7,7)
ci('sh49',[49])
nodes.append(helper.make_node('Reshape',['score','sh49'],['scoref']))
nodes.append(helper.make_node('ArgMax',['scoref'],['bi'],axis=0,keepdims=0))  # scalar
ci('seven',7)
nodes.append(helper.make_node('Div',['bi','seven'],['r0']))
nodes.append(helper.make_node('Mod',['bi','seven'],['c0']))
ci('rng3',[0,1,2])
nodes.append(helper.make_node('Add',['r0','rng3'],['ridx']))
nodes.append(helper.make_node('Add',['c0','rng3'],['cidx']))

# gather 3x3 is1 sub-block (1,1,9,9)->(1,1,3,3)
nodes.append(helper.make_node('Gather',['is1','ridx'],['gr'],axis=2))   # (1,1,3,9)
nodes.append(helper.make_node('Gather',['gr','cidx'],['blk'],axis=3))   # (1,1,3,3) =is1 of block
# ch8 = 1 - blk
ci('onef33',np.ones((1,1,3,3),dtype=np.float32),TP.FLOAT)
nodes.append(helper.make_node('Sub',['onef33','blk'],['blk8']))
# assemble (1,10,3,3): zeros ch0, blk at ch1, zeros 2..7, blk8 at ch8, zeros ch9
ci('z133',np.zeros((1,1,3,3),dtype=np.float32),TP.FLOAT)
ci('z633',np.zeros((1,6,3,3),dtype=np.float32),TP.FLOAT)
nodes.append(helper.make_node('Concat',['z133','blk','z633','blk8','z133'],['blk10'],axis=1))  # (1,10,3,3)
nodes.append(helper.make_node('Pad',['blk10'],['output'],mode='constant',pads=[0,0,0,0,0,0,27,27],value=0.0))

g=helper.make_graph(nodes,'t271',
    [helper.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])],
    [helper.make_tensor_value_info('output',TP.FLOAT,[1,10,30,30])], inits)
m=helper.make_model(g, opset_imports=[helper.make_opsetid('',10)])
m.ir_version=6
onnx.save(m, OUT)
print('saved', OUT)
mem,params,tot,wrong=L.cost_and_verify(OUT,271)
print(f'mem={mem} params={params} cost={tot} wrong={wrong}')
