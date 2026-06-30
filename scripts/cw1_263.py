"""task263: stack of 3..5 blocks (3x3 each, vertical OR horizontal); output the
block whose binary occupancy pattern is UNIQUE (the others share a common pattern).
Output keeps its own color.

Candidate blocks (orientation-agnostic, static): V0..V4 = rows[3k:3k+3]xcols[0:3];
H1..H4 = rows[0:3]xcols[3k:3k+3] (k=1..4). 'valid' = block has any nonzero cell.
Rule: among valid blocks, the unique one differs from the per-cell majority pattern.

Index-based: a single 1x1 channel Conv collapses the one-hot to a (1,1,30,30) COLOR
grid; the 9 candidate 3x3 blocks are sliced from that 1-channel grid (NO 10-channel
strips, NO Conv shape-feature maps). Uniqueness via per-cell majority over a (9,9)
occupancy matrix; the selected block's colors are gathered and the (1,10,3,3) one-hot
is padded to the free output. Eliminated: the occw/csw3 Conv float feature maps.
"""
import sys,onnx,numpy as np
from onnx import helper,TensorProto as TP,numpy_helper as nh
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])

def k(name,arr,dt): return nh.from_array(np.array(arr,dtype=dt),name=name)
inits=[]; nodes=[]

# 1-channel color grid via 1x1 channel Conv
inits.append(k('cw',np.arange(10,dtype=np.float32).reshape(1,10,1,1),np.float32))
nodes.append(helper.make_node('Conv',['input','cw'],['colorf']))     # (1,1,30,30) float
nodes.append(helper.make_node('Cast',['colorf'],['colori'],to=TP.INT32))  # (1,1,30,30)

# slice the 9 candidate 3x3 blocks, flatten -> (9,9) color matrix
offs=[(3*j,0) for j in range(5)]+[(0,3*j) for j in range(1,5)]  # V0..V4, H1..H4
inits.append(k('ax23',[2,3],np.int64)); inits.append(k('sh19',[1,9],np.int64))
flat=[]
for bi,(r0,c0) in enumerate(offs):
    inits.append(k(f's{bi}',[r0,c0],np.int64)); inits.append(k(f'e{bi}',[r0+3,c0+3],np.int64))
    nodes.append(helper.make_node('Slice',['colori',f's{bi}',f'e{bi}','ax23'],[f'b{bi}']))
    nodes.append(helper.make_node('Reshape',[f'b{bi}','sh19'],[f'bf{bi}'])); flat.append(f'bf{bi}')
nodes.append(helper.make_node('Concat',flat,['colmat'],axis=0))       # (9,9) int32

# occupancy (9,9) float
inits.append(k('zero_i',0,np.int32))
nodes.append(helper.make_node('Equal',['colmat','zero_i'],['iszero']))
nodes.append(helper.make_node('Not',['iszero'],['isocc']))
nodes.append(helper.make_node('Cast',['isocc'],['occ'],to=TP.FLOAT))  # (9,9)

# valid blocks (pop>0)
nodes.append(helper.make_node('ReduceSum',['occ'],['pop'],axes=[1],keepdims=1))  # (9,1)
inits.append(k('zerof',0.0,np.float32))
nodes.append(helper.make_node('Greater',['pop','zerof'],['validb']))
nodes.append(helper.make_node('Cast',['validb'],['valid'],to=TP.FLOAT))  # (9,1)

# per-cell majority among valid blocks
nodes.append(helper.make_node('Mul',['occ','valid'],['occv']))
nodes.append(helper.make_node('ReduceSum',['occv'],['cellsum'],axes=[0],keepdims=1)) # (1,9)
nodes.append(helper.make_node('ReduceSum',['valid'],['nv'],axes=[0],keepdims=1))     # (1,1)
inits.append(k('two',2.0,np.float32))
nodes.append(helper.make_node('Mul',['cellsum','two'],['cellsum2']))
nodes.append(helper.make_node('Greater',['cellsum2','nv'],['maj_b']))   # (1,9)
nodes.append(helper.make_node('Cast',['maj_b'],['maj'],to=TP.FLOAT))    # (1,9)
# distance to majority per block
nodes.append(helper.make_node('Sub',['occ','maj'],['dmm']))
nodes.append(helper.make_node('Mul',['dmm','dmm'],['dmm2']))
nodes.append(helper.make_node('ReduceSum',['dmm2'],['dist'],axes=[1],keepdims=1))  # (9,1)
inits.append(k('half',0.5,np.float32))
nodes.append(helper.make_node('Greater',['dist','half'],['big_b']))     # (9,1)
nodes.append(helper.make_node('Cast',['big_b'],['bigf'],to=TP.FLOAT))
nodes.append(helper.make_node('Mul',['bigf','valid'],['sel']))          # (9,1) one-hot

# selected colors: sel^T(1,9) @ colmat_f(9,9) -> (1,9)
nodes.append(helper.make_node('Cast',['colmat'],['colmatf'],to=TP.FLOAT))
nodes.append(helper.make_node('Transpose',['sel'],['selrow'],perm=[1,0]))
nodes.append(helper.make_node('MatMul',['selrow','colmatf'],['outflat']))  # (1,9)
inits.append(k('sh1133',[1,1,3,3],np.int64))
nodes.append(helper.make_node('Reshape',['outflat','sh1133'],['out33f']))
nodes.append(helper.make_node('Cast',['out33f'],['out33'],to=TP.INT32))
inits.append(k('rng',np.arange(10,dtype=np.int32).reshape(1,10,1,1),np.int32))
nodes.append(helper.make_node('Equal',['out33','rng'],['oh33_b']))      # (1,10,3,3)
nodes.append(helper.make_node('Cast',['oh33_b'],['oh33'],to=TP.FLOAT))
nodes.append(helper.make_node('Pad',['oh33'],['output'],mode='constant',
                              pads=[0,0,0,0, 0,0,27,27],value=0.0))      # free output

gin=helper.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])
gout=helper.make_tensor_value_info('output',TP.FLOAT,[1,10,30,30])
graph=helper.make_graph(nodes,'t263',[gin],[gout],inits)
model=helper.make_model(graph,opset_imports=[helper.make_operatorsetid('',10)])
model.ir_version=7
outp=f'{ROOT}/data/processed/campaign_w1_c/models/task263.onnx'
onnx.save(model,outp); print("saved",outp)
