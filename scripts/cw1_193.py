"""Task 193: keep cells belonging to a 2x2 fully-filled block (2x2 morphological
opening of the foreground); zero everything else. All examples monochrome.
Minimal: ONE Conv fuses foreground-extraction + 2x2 erosion. Morphology runs on a
cropped 20x20 fp16 region; the dilation map is Padded (fp16) back to 30x30 before
thresholding so the final index grid M is built at 30x30 with cheap dtypes, and
output = Equal(M, palette) is FREE. present from the square-grid N trick (no second
colorgrid conv). color = ReduceMax . arange.
Eliminates the separate 30x30 colorgrid + foreground-binarize + a 2nd big conv."""
import sys, numpy as np, onnx
from onnx import helper, TensorProto as TP
sys.path.insert(0,'scripts'); import cw1_h_lib as L

ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
OUT=f'{ROOT}/data/processed/campaign_w1_h/models/task193.onnx'
S=20  # max grid size

nodes=[]; inits=[]
def ci(name, arr, dtype):
    a=np.asarray(arr); inits.append(helper.make_tensor(name, dtype, list(a.shape), a.ravel().tolist()))

# 1) fused foreground 2x2 erosion -> count of fg cells (ch1-9) per 2x2 window
K=np.zeros((1,10,2,2),dtype=np.float32); K[0,1:,:,:]=1.0
ci('K',K,TP.FLOAT)
nodes.append(helper.make_node('Conv',['input','K'],['cnt'],kernel_shape=[2,2]))  # (1,1,29,29) window top-left (r,c)
# crop to (S-1)x(S-1) windows region, cast fp16
ci('cst',[0,0],TP.INT64); ci('cenw',[S-1,S-1],TP.INT64); ci('cax',[2,3],TP.INT64)
nodes.append(helper.make_node('Slice',['cnt','cst','cenw','cax'],['cntW']))   # (1,1,S-1,S-1)
nodes.append(helper.make_node('Cast',['cntW'],['cnth'],to=TP.FLOAT16))
ci('thr',np.array(3.5,dtype=np.float16),TP.FLOAT16)
nodes.append(helper.make_node('Greater',['cnth','thr'],['fullb']))            # (1,1,S-1,S-1) bool
nodes.append(helper.make_node('Cast',['fullb'],['fullf'],to=TP.FLOAT16))
# dilate windows back to cells: ConvTranspose 2x2 ones -> (1,1,S,S)
ci('D',np.ones((1,1,2,2),dtype=np.float16),TP.FLOAT16)
nodes.append(helper.make_node('ConvTranspose',['fullf','D'],['dil'],kernel_shape=[2,2]))  # (1,1,S,S)
# pad fp16 dil to 30x30, then threshold -> keep (bool 30x30)
nodes.append(helper.make_node('Pad',['dil'],['dil30'],mode='constant',pads=[0,0,0,0,0,0,30-S,30-S],value=0.0))  # (1,1,30,30) fp16
ci('half',np.array(0.5,dtype=np.float16),TP.FLOAT16)
nodes.append(helper.make_node('Greater',['dil30','half'],['keep']))           # (1,1,30,30) bool

# 2) present via square-grid N trick (full 30x30)
nodes.append(helper.make_node('ReduceSum',['input'],['rowcnt'],axes=[1,3],keepdims=1))  # (1,1,30,1)
nodes.append(helper.make_node('ReduceMax',['rowcnt'],['Nf'],axes=[2],keepdims=1))        # (1,1,1,1)
ci('rangeH',np.arange(30,dtype=np.float32).reshape(1,1,30,1),TP.FLOAT)
ci('rangeW',np.arange(30,dtype=np.float32).reshape(1,1,1,30),TP.FLOAT)
nodes.append(helper.make_node('Less',['rangeH','Nf'],['rin']))   # (1,1,30,1)
nodes.append(helper.make_node('Less',['rangeW','Nf'],['cin']))   # (1,1,1,30)
nodes.append(helper.make_node('And',['rin','cin'],['present']))  # (1,1,30,30) bool

# 3) single color value
nodes.append(helper.make_node('ReduceMax',['input'],['chmax'],axes=[2,3],keepdims=1))  # (1,10,1,1)
ci('palette',np.arange(10,dtype=np.float32).reshape(1,10,1,1),TP.FLOAT)
nodes.append(helper.make_node('Mul',['chmax','palette'],['cc']))
nodes.append(helper.make_node('ReduceSum',['cc'],['colf'],axes=[1,2,3],keepdims=1))    # (1,1,1,1)
nodes.append(helper.make_node('Cast',['colf'],['color'],to=TP.INT32))

# 4) M (int32 30x30): kept&present->color ; present->0 ; else sentinel 99 ; output=Equal (FREE)
nodes.append(helper.make_node('And',['keep','present'],['kp']))
ci('zero32',np.array(0,dtype=np.int32),TP.INT32)
nodes.append(helper.make_node('Where',['kp','color','zero32'],['Mfg']))   # color or 0
ci('sent',np.array(99,dtype=np.int32),TP.INT32)
nodes.append(helper.make_node('Where',['present','Mfg','sent'],['M']))     # (1,1,30,30)
ci('palette10',np.arange(10,dtype=np.int32).reshape(1,10,1,1),TP.INT32)
nodes.append(helper.make_node('Equal',['M','palette10'],['output']))      # (1,10,30,30) bool FREE

g=helper.make_graph(nodes,'t193',
    [helper.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])],
    [helper.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])], inits)
m=helper.make_model(g, opset_imports=[helper.make_opsetid('',10)])
m.ir_version=6
onnx.save(m, OUT)
print('saved', OUT)
mem,params,tot,wrong=L.cost_and_verify(OUT,193)
print(f'mem={mem} params={params} cost={tot} wrong={wrong}')
