import os
import numpy as np,onnx
from onnx import helper as h, TensorProto as TP
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
nodes=[];inits=[]
def C(n,a,dt):
    inits.append(h.make_tensor(n,dt,a.shape,a.flatten().tolist()));return n

# channel-3 mask within 16x16
C('s_c3',np.array([3,0,0],np.int64),TP.INT64)
C('e_c3',np.array([4,16,16],np.int64),TP.INT64)
C('ax_c3',np.array([1,2,3],np.int64),TP.INT64)
nodes.append(h.make_node('Slice',['input','s_c3','e_c3','ax_c3'],['ch3f']))
nodes.append(h.make_node('Cast',['ch3f'],['ch3'],to=TP.UINT8))
nodes.append(h.make_node('ReduceMax',['ch3'],['rowhas'],axes=[3],keepdims=0)) # (1,1,16)
nodes.append(h.make_node('ReduceMax',['ch3'],['colhas'],axes=[2],keepdims=0)) # (1,1,16)
C('ar16',np.arange(16,dtype=np.int32).reshape(1,1,16),TP.INT32)
C('big',np.array(1000,np.int32),TP.INT32)
C('one_i',np.array(1,np.int32),TP.INT32)
nodes.append(h.make_node('Cast',['rowhas'],['rowhas_i'],to=TP.INT32))
nodes.append(h.make_node('Cast',['colhas'],['colhas_i'],to=TP.INT32))
nodes.append(h.make_node('Sub',['one_i','rowhas_i'],['rnot']))
nodes.append(h.make_node('Sub',['one_i','colhas_i'],['cnot']))
nodes.append(h.make_node('Mul',['rnot','big'],['rpen']))
nodes.append(h.make_node('Mul',['cnot','big'],['cpen']))
nodes.append(h.make_node('Add',['ar16','rpen'],['rcand']))
nodes.append(h.make_node('Add',['ar16','cpen'],['ccand']))
nodes.append(h.make_node('ReduceMin',['rcand'],['r0_'],axes=[2],keepdims=1)) # (1,1,1)
nodes.append(h.make_node('ReduceMin',['ccand'],['c0_'],axes=[2],keepdims=1))
# index vectors r0+[0..4], length5 static -> via Add of r0 scalar with const [0,1,2,3,4]
C('off5',np.arange(5,dtype=np.int32).reshape(1,1,5),TP.INT32)
nodes.append(h.make_node('Add',['r0_','off5'],['ridx_']))  # (1,1,5)
nodes.append(h.make_node('Add',['c0_','off5'],['cidx_']))
nodes.append(h.make_node('Reshape',['ridx_','sh5'],['ridx']))
nodes.append(h.make_node('Reshape',['cidx_','sh5'],['cidx']))
C('sh5',np.array([5],np.int64),TP.INT64)
nodes.append(h.make_node('Cast',['ridx'],['ridxl'],to=TP.INT64))
nodes.append(h.make_node('Cast',['cidx'],['cidxl'],to=TP.INT64))

# color grid 16x16 uint8 via Conv collapse
w=np.arange(10,dtype=np.float32).reshape(1,10,1,1);C('Wcol',w,TP.FLOAT)
nodes.append(h.make_node('Conv',['input','Wcol'],['cgfull']))
C('s16',np.array([0,0],np.int64),TP.INT64)
C('e16',np.array([16,16],np.int64),TP.INT64)
C('ax23',np.array([2,3],np.int64),TP.INT64)
nodes.append(h.make_node('Slice',['cgfull','s16','e16','ax23'],['cg16f']))
nodes.append(h.make_node('Cast',['cg16f'],['cg16'],to=TP.UINT8)) # (1,1,16,16)
# rot180
C('rs',np.array([15,15],np.int64),TP.INT64)
C('re',np.array([-17,-17],np.int64),TP.INT64)
C('rst',np.array([-1,-1],np.int64),TP.INT64)
nodes.append(h.make_node('Slice',['cg16','rs','re','ax23','rst'],['rot'])) # (1,1,16,16)
# squeeze to (16,16)
nodes.append(h.make_node('Reshape',['rot','sh1616'],['rot2']))
C('sh1616',np.array([16,16],np.int64),TP.INT64)
# gather rows then cols: rows = Gather(rot2, ridxl, axis=0) -> (5,16); then Gather(.,cidxl,axis=1)->(5,5)
nodes.append(h.make_node('Gather',['rot2','ridxl'],['grows'],axis=0)) # (5,16)
nodes.append(h.make_node('Gather',['grows','cidxl'],['gsel'],axis=1)) # (5,5) uint8
# pad to 30x30
nodes.append(h.make_node('Reshape',['gsel','sh1155'],['gsel4']))
C('sh1155',np.array([1,1,5,5],np.int64),TP.INT64)
C('pads',np.array([0,0,0,0, 0,0,25,25],np.int64),TP.INT64)
C('zero_u8',np.array(255,np.uint8),TP.UINT8)
nodes.append(h.make_node('Pad',['gsel4','pads','zero_u8'],['gpad'])) # (1,1,30,30)
karr=np.arange(10,dtype=np.uint8).reshape(1,10,1,1);C('karr',karr,TP.UINT8)
nodes.append(h.make_node('Equal',['gpad','karr'],['output']))
inp=h.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])
out=h.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])
g=h.make_graph(nodes,'t351',[inp],[out],inits)
m=h.make_model(g,opset_imports=[h.make_operatorsetid('',13)]);m.ir_version=7
outdir=os.path.join(ROOT,'data','processed','campaign_w2_E','models')
os.makedirs(outdir,exist_ok=True)
onnx.save(m,os.path.join(outdir,'task351.onnx'));print('saved task351')
