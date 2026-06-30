"""Task 141: a single colored pixel emits its two full diagonals (X) across the
square grid; cell (r,c) lit iff |r-r0|==|c-c0|.
Minimal: extract r0 (row-sum conv), c0 (col-sum conv), srccolor (channel-count
ReduceSum . arange) -> scalars. dr=|R-r0| is (30,1), dc=|C-c0| is (1,30); lit =
Equal(dr,dc) broadcasts to a SINGLE (30,30) grid. output = Where(lit, onehot(color),
onehot(0)). Eliminates every (1,10,*) / 30x30-float intermediate; one 900B grid."""
import sys, numpy as np, onnx
from onnx import helper, TensorProto as TP
sys.path.insert(0,'scripts'); import cw1_h_lib as L

ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
OUT=f'{ROOT}/data/processed/campaign_w1_h/models/task141.onnx'

nodes=[]; inits=[]
def ci(name, arr, dtype):
    a=np.asarray(arr); inits.append(helper.make_tensor(name, dtype, list(a.shape), a.ravel().tolist()))

# nonzero-mask = sum over color channels 1..9 (W_row sums width for nonzero channels)
W_row=np.zeros((1,10,1,30),dtype=np.float32); W_row[0,1:,0,:]=1.0
ci('W_row',W_row,TP.FLOAT)
W_col=np.zeros((1,10,30,1),dtype=np.float32); W_col[0,1:,:,0]=1.0
ci('W_col',W_col,TP.FLOAT)
nodes.append(helper.make_node('Conv',['input','W_row'],['srow'],kernel_shape=[1,30]))  # (1,1,30,1)
nodes.append(helper.make_node('Conv',['input','W_col'],['scol'],kernel_shape=[30,1]))  # (1,1,1,30)
ci('rangeH',np.arange(30,dtype=np.float32).reshape(1,1,30,1),TP.FLOAT)
ci('rangeW',np.arange(30,dtype=np.float32).reshape(1,1,1,30),TP.FLOAT)
nodes.append(helper.make_node('Mul',['srow','rangeH'],['rw']))
nodes.append(helper.make_node('Mul',['scol','rangeW'],['cw']))
nodes.append(helper.make_node('ReduceSum',['rw'],['r0f'],axes=[2,3],keepdims=1))  # (1,1,1,1) float
nodes.append(helper.make_node('ReduceSum',['cw'],['c0f'],axes=[2,3],keepdims=1))
nodes.append(helper.make_node('Cast',['r0f'],['r0'],to=TP.INT32))
nodes.append(helper.make_node('Cast',['c0f'],['c0'],to=TP.INT32))

# srccolor = sum_k k * count_k
nodes.append(helper.make_node('ReduceSum',['input'],['chcount'],axes=[2,3],keepdims=1))  # (1,10,1,1)
ci('palette',np.arange(10,dtype=np.float32).reshape(1,10,1,1),TP.FLOAT)
nodes.append(helper.make_node('Mul',['chcount','palette'],['cc']))
nodes.append(helper.make_node('ReduceSum',['cc'],['srccolorf'],axes=[1,2,3],keepdims=1))  # (1,1,1,1)
nodes.append(helper.make_node('Cast',['srccolorf'],['srccolor'],to=TP.INT32))

# dr=|R-r0| (1,1,30,1), dc=|C-c0| (1,1,1,30)  (int32)
ci('rangeHi',np.arange(30,dtype=np.int32).reshape(1,1,30,1),TP.INT32)
ci('rangeWi',np.arange(30,dtype=np.int32).reshape(1,1,1,30),TP.INT32)
nodes.append(helper.make_node('Sub',['rangeHi','r0'],['dr']))
nodes.append(helper.make_node('Abs',['dr'],['adr']))
nodes.append(helper.make_node('Sub',['rangeWi','c0'],['dc']))
nodes.append(helper.make_node('Abs',['dc'],['adc']))
nodes.append(helper.make_node('Equal',['adr','adc'],['lit']))  # (1,1,30,30) bool  [diagonal]

# grid extent N: per-row count of in-grid cells (channel-sum>0) -> ReduceMax over rows
nodes.append(helper.make_node('ReduceSum',['input'],['rowcnt'],axes=[1,3],keepdims=1))  # (1,1,30,1)
nodes.append(helper.make_node('ReduceMax',['rowcnt'],['Nf'],axes=[2],keepdims=1))        # (1,1,1,1)
nodes.append(helper.make_node('Less',['rangeH','Nf'],['rin']))   # (1,1,30,1) bool
nodes.append(helper.make_node('Less',['rangeW','Nf'],['cin']))   # (1,1,1,30) bool
nodes.append(helper.make_node('And',['rin','cin'],['present']))  # (1,1,30,30) bool

# M (uint8): lit -> srccolor, else 0 ; then non-present -> 99 sentinel
nodes.append(helper.make_node('Cast',['srccolor'],['srccolorh'],to=TP.FLOAT16))  # (1,1,1,1)
ci('zeroh',np.array(0,dtype=np.float16),TP.FLOAT16)
nodes.append(helper.make_node('Where',['lit','srccolorh','zeroh'],['Mraw']))  # (1,1,30,30) fp16
ci('senth',np.array(99,dtype=np.float16),TP.FLOAT16)
nodes.append(helper.make_node('Where',['present','Mraw','senth'],['M']))  # (1,1,30,30)
ci('palette10',np.arange(10,dtype=np.float16).reshape(1,10,1,1),TP.FLOAT16)
nodes.append(helper.make_node('Equal',['M','palette10'],['output']))  # (1,10,30,30) bool

g=helper.make_graph(nodes,'t141',
    [helper.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])],
    [helper.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])], inits)
m=helper.make_model(g, opset_imports=[helper.make_opsetid('',10)])
m.ir_version=6
onnx.save(m, OUT)
print('saved', OUT)
mem,params,tot,wrong=L.cost_and_verify(OUT,141)
print(f'mem={mem} params={params} cost={tot} wrong={wrong}')
