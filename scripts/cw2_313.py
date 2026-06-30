import sys,os,json,numpy as np,onnx
from onnx import helper,TensorProto,numpy_helper as nh
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
N=313
OUT=f'{ROOT}/data/processed/campaign_w2_D/models/task{N:03d}.onnx'

def const(name,arr): return helper.make_tensor(name,
    {np.dtype('uint8'):TensorProto.UINT8,np.dtype('int64'):TensorProto.INT64,
     np.dtype('float32'):TensorProto.FLOAT,np.dtype('bool'):TensorProto.BOOL}[arr.dtype],
     arr.shape,arr.flatten().tolist())

# index maps (flat into 900) for pc=2 and pc=3
idx2=np.array([[ (i%2)*30 + (j+1)%2 for j in range(30)] for i in range(30)],np.int64)
idx3=np.array([[ (i%2)*30 + (j+1)%3 for j in range(30)] for i in range(30)],np.int64)
# gather positions for r0,r1,r2,r3,r4,r5 in row0 of flat: indices 0,1,2,3,4,5
rsel=np.array([0,3,1,4,2,5],np.int64)  # we'll gather r0,r3,r1,r4,r2,r5
range10=np.arange(10,dtype=np.uint8).reshape(1,10,1,1)

inits=[
 const('convw',np.arange(10,dtype=np.float32).reshape(10,1,1,1)),  # wait conv weight shape (out,in,kh,kw)=(1,10,1,1)
]
# fix conv weight: (1,10,1,1)
convw=np.arange(10,dtype=np.float32).reshape(1,10,1,1)
inits=[const('convw',convw),
       const('idx2',idx2),const('idx3',idx3),
       const('rsel',rsel),
       const('range10',range10),
       const('flatshape',np.array([900],np.int64)),
]
nodes=[]
# 1) color grid float (1,1,30,30)
nodes.append(helper.make_node('Conv',['input','convw'],['cg_f'],kernel_shape=[1,1]))
# 2) cast to uint8
nodes.append(helper.make_node('Cast',['cg_f'],['cg_u8'],to=TensorProto.UINT8))
# 3) flatten to (900,)
nodes.append(helper.make_node('Reshape',['cg_u8','flatshape'],['cg_flat']))
# 4) gather index maps -> (30,30) uint8 each
nodes.append(helper.make_node('Gather',['cg_flat','idx2'],['out2']))  # axis0
nodes.append(helper.make_node('Gather',['cg_flat','idx3'],['out3']))
# 5) is3 condition from first row vals
nodes.append(helper.make_node('Gather',['cg_flat','rsel'],['rv']))  # (6,) uint8: rv=[r0,r3,r1,r4,r2,r5]
# split rv into individual via Gather of single indices
for k,nm in enumerate(['r0','r3','r1','r4','r2','r5']):
    inits.append(const(f'i{k}',np.array([k],np.int64)))
    nodes.append(helper.make_node('Gather',['rv',f'i{k}'],[nm]))  # (1,) uint8
# eqs: r0==r3, r1==r4, r2==r5, r0==r2, r1==r3
nodes.append(helper.make_node('Equal',['r0','r3'],['e03']))
nodes.append(helper.make_node('Equal',['r1','r4'],['e14']))
nodes.append(helper.make_node('Equal',['r2','r5'],['e25']))
nodes.append(helper.make_node('Equal',['r0','r2'],['e02']))
nodes.append(helper.make_node('Equal',['r1','r3'],['e13']))
nodes.append(helper.make_node('And',['e03','e14'],['a1']))
nodes.append(helper.make_node('And',['a1','e25'],['a2']))     # period-3 columns agree
nodes.append(helper.make_node('And',['e02','e13'],['per2']))  # also looks like period2
nodes.append(helper.make_node('Not',['per2'],['nper2']))
nodes.append(helper.make_node('And',['a2','nper2'],['is3']))  # (1,) bool
# 6) select
nodes.append(helper.make_node('Where',['is3','out3','out2'],['outcg']))  # (30,30) uint8
# 6b) mask: padding cells of the color grid are 0 (no color-0 in real input); set output
#     there to sentinel 100 so Equal with 0..9 yields all-False (=> all-zero one-hot in padding).
cg2d_shape=np.array([30,30],np.int64)
inits.append(const('cg2dshape',cg2d_shape))
nodes.append(helper.make_node('Reshape',['cg_u8','cg2dshape'],['cg2d']))  # (30,30) uint8
inits.append(const('z_u8',np.array(0,np.uint8)))
nodes.append(helper.make_node('Greater',['cg2d','z_u8'],['active2d']))     # (30,30) bool
inits.append(const('sent',np.array(100,np.uint8)))
nodes.append(helper.make_node('Where',['active2d','outcg','sent'],['outm']))  # (30,30) uint8
# 7) one-hot
inits.append(const('ax01',np.array([0,1],np.int64)))
nodes.append(helper.make_node('Unsqueeze',['outm','ax01'],['oc1']))  # (1,1,30,30)
nodes.append(helper.make_node('Equal',['oc1','range10'],['output']))   # (1,10,30,30) bool

g=helper.make_graph(nodes,'t313',
    [helper.make_tensor_value_info('input',TensorProto.FLOAT,[1,10,30,30])],
    [helper.make_tensor_value_info('output',TensorProto.BOOL,[1,10,30,30])],
    inits)
m=helper.make_model(g,opset_imports=[helper.make_operatorsetid("",13)])
m.ir_version=7
os.makedirs(os.path.dirname(OUT),exist_ok=True)
onnx.save(m,OUT)
print("saved",OUT)
