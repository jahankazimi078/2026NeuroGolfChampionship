import sys, onnx, numpy as np, os
from onnx import helper, TensorProto as TP, numpy_helper as nh
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
nodes=[]; inits=[]
def const(name, arr, dt): inits.append(nh.from_array(np.asarray(arr,dtype=dt), name))
S=12

# crop input (1,10,S,S)
const('cs', np.array([0,0,0,0],dtype=np.int64),np.int64)
const('ce', np.array([1,10,S,S],dtype=np.int64),np.int64)
const('cax', np.array([0,1,2,3],dtype=np.int64),np.int64)
nodes.append(helper.make_node('Slice',['input','cs','ce','cax'],['crop']))
# index grid via ArgMax over channels (avoids (1,10,S,S) float weighted product)
nodes.append(helper.make_node('ArgMax',['crop'],['cmap64'],axis=1,keepdims=1))  # (1,1,S,S) int64
nodes.append(helper.make_node('Cast',['cmap64'],['cmap'],to=TP.UINT8))  # uint8 index grid
# ingrid mask (any channel incl 0) -> uint8
nodes.append(helper.make_node('ReduceMax',['crop'],['ingm'],axes=[1],keepdims=1))  # float
const('halff', np.array(0.5,dtype=np.float32),np.float32)
nodes.append(helper.make_node('Greater',['ingm','halff'],['ingrid_b']))  # (1,1,S,S) bool

# masks on uint8 cmap
const('u5', np.array(5,dtype=np.uint8),np.uint8)
const('u0', np.array(0,dtype=np.uint8),np.uint8)
nodes.append(helper.make_node('Equal',['cmap','u5'],['is5_b']))   # (1,1,S,S) bool
nodes.append(helper.make_node('Equal',['cmap','u0'],['isbg_b']))  # color0
nodes.append(helper.make_node('Or',['is5_b','isbg_b'],['notshape_b']))
nodes.append(helper.make_node('Not',['notshape_b'],['shp_b']))   # shape = nonzero & !=5

# locate 5 (float coords)
nodes.append(helper.make_node('Cast',['is5_b'],['is5f'],to=TP.FLOAT))
const('arSr', np.arange(S,dtype=np.float32).reshape(1,1,S,1),np.float32)
const('arSc', np.arange(S,dtype=np.float32).reshape(1,1,1,S),np.float32)
nodes.append(helper.make_node('Mul',['is5f','arSr'],['f5r'])); nodes.append(helper.make_node('ReduceSum',['f5r'],['fr'],keepdims=1))
nodes.append(helper.make_node('Mul',['is5f','arSc'],['f5c'])); nodes.append(helper.make_node('ReduceSum',['f5c'],['fc'],keepdims=1))
# shape bbox min -> center=min+1
const('bigf', np.array(999,dtype=np.float32),np.float32)
nodes.append(helper.make_node('Where',['shp_b','arSr','bigf'],['shr'])); nodes.append(helper.make_node('ReduceMin',['shr'],['r0'],keepdims=1))
nodes.append(helper.make_node('Where',['shp_b','arSc','bigf'],['shc'])); nodes.append(helper.make_node('ReduceMin',['shc'],['c0'],keepdims=1))
const('onef', np.array(1,dtype=np.float32),np.float32)
nodes.append(helper.make_node('Add',['r0','onef'],['cr'])); nodes.append(helper.make_node('Add',['c0','onef'],['cc']))
nodes.append(helper.make_node('Sub',['fr','cr'],['dr'])); nodes.append(helper.make_node('Sub',['fc','cc'],['dc']))
nodes.append(helper.make_node('ReduceSum',['dr'],['dr_s'],keepdims=0)); nodes.append(helper.make_node('ReduceSum',['dc'],['dc_s'],keepdims=0))
const('arSf', np.arange(S,dtype=np.float32),np.float32)
nodes.append(helper.make_node('Sub',['arSf','dr_s'],['ridx0'])); nodes.append(helper.make_node('Sub',['arSf','dc_s'],['cidx0']))
const('fSm1', np.array(S-1,dtype=np.float32),np.float32); const('f0', np.array(0,dtype=np.float32),np.float32)
nodes.append(helper.make_node('Max',['ridx0','f0'],['ria'])); nodes.append(helper.make_node('Min',['ria','fSm1'],['rif']))
nodes.append(helper.make_node('Max',['cidx0','f0'],['cia'])); nodes.append(helper.make_node('Min',['cia','fSm1'],['cif']))
nodes.append(helper.make_node('Cast',['rif'],['ridx'],to=TP.INT32)); nodes.append(helper.make_node('Cast',['cif'],['cidx'],to=TP.INT32))
# in-range masks
const('nhalf', np.array(-0.5,dtype=np.float32),np.float32); const('fShalf', np.array(S-0.5,dtype=np.float32),np.float32)
nodes.append(helper.make_node('Greater',['ridx0','nhalf'],['rge'])); nodes.append(helper.make_node('Less',['ridx0','fShalf'],['rle'])); nodes.append(helper.make_node('And',['rge','rle'],['rok_b']))
nodes.append(helper.make_node('Greater',['cidx0','nhalf'],['cge'])); nodes.append(helper.make_node('Less',['cidx0','fShalf'],['cle'])); nodes.append(helper.make_node('And',['cge','cle'],['cok_b']))
const('shr4', np.array([1,1,S,1],dtype=np.int64),np.int64); const('shc4', np.array([1,1,1,S],dtype=np.int64),np.int64)
nodes.append(helper.make_node('Reshape',['rok_b','shr4'],['rok4'])); nodes.append(helper.make_node('Reshape',['cok_b','shc4'],['cok4']))
nodes.append(helper.make_node('And',['rok4','cok4'],['rng_b']))
# gather uint8 cmap and shp mask
nodes.append(helper.make_node('Gather',['cmap','ridx'],['g1'],axis=2)); nodes.append(helper.make_node('Gather',['g1','cidx'],['g2'],axis=3))  # uint8
nodes.append(helper.make_node('Gather',['shp_b','ridx'],['gs1'],axis=2)); nodes.append(helper.make_node('Gather',['gs1','cidx'],['gs2_b'],axis=3))  # bool
nodes.append(helper.make_node('And',['gs2_b','rng_b'],['stamp_b']))
# base = is5? 0 : cmap   (5 cell -> background 0)
nodes.append(helper.make_node('Where',['is5_b','u0','cmap'],['base']))  # uint8
nodes.append(helper.make_node('Where',['stamp_b','g2','base'],['res']))  # uint8
const('u99', np.array(99,dtype=np.uint8),np.uint8)
nodes.append(helper.make_node('Where',['ingrid_b','res','u99'],['outi']))  # uint8 (1,1,S,S)
# pad the (1,1,S,S) index grid to (1,1,30,30) with sentinel 99, THEN one-hot directly into 'output' (free)
const('pads', np.array([0,0,0,0, 0,0,30-S,30-S],dtype=np.int64),np.int64)
const('zpad', np.array(99,dtype=np.uint8),np.uint8)
nodes.append(helper.make_node('Pad',['outi','pads','zpad'],['outipad'], mode='constant'))  # (1,1,30,30) uint8
const('ar10u', np.arange(10,dtype=np.uint8).reshape(1,10,1,1),np.uint8)
nodes.append(helper.make_node('Equal',['outipad','ar10u'],['output']))  # (1,10,30,30) bool == 'output' (free)

g=helper.make_graph(nodes,'t206',
    [helper.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])],
    [helper.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])], inits)
m=helper.make_model(g, opset_imports=[helper.make_opsetid('',11)], ir_version=7)
outp=f'{ROOT}/data/processed/campaign_w1_d/models/task206.onnx'
os.makedirs(os.path.dirname(outp),exist_ok=True)
onnx.save(m,outp); print("saved",outp)
