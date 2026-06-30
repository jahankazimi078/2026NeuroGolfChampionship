"""Task 22: each colored cell is placed in a 3x3 frame at its offset from a nearby
gray(5); center is 5. Output[1+dr,1+dc] = sum over 5-positions of color at
(5+offset). Conv-free of the heavy float colorgrid: keep the colorgrid + shift-
correlation but in float16 and merge to a single shifted product, eliminating one
of the two (1,9,11,11) float maps and halving the colorgrid tensor."""
import sys, numpy as np, onnx
from onnx import helper, TensorProto as TP
sys.path.insert(0,'scripts'); import cw1_h_lib as L

ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
OUT=f'{ROOT}/data/processed/campaign_w1_h/models/task022.onnx'

nodes=[]; inits=[]
def ci(name, arr, dtype):
    a=np.asarray(arr); inits.append(helper.make_tensor(name, dtype, list(a.shape), a.ravel().tolist()))

# colorgrid = sum_c c*input[c] via 1x1 conv (fp32), slice 11x11, cast fp16
ci('cmap32', np.arange(10,dtype=np.float32).reshape(1,10,1,1), TP.FLOAT)
nodes.append(helper.make_node('Conv',['input','cmap32'],['idx30'],kernel_shape=[1,1]))  # (1,1,30,30) f32
ci('gst',[0,0],TP.INT64); ci('gen',[11,11],TP.INT64); ci('gax',[2,3],TP.INT64)
nodes.append(helper.make_node('Slice',['idx30','gst','gen','gax'],['idx11f']))  # (1,1,11,11) f32
nodes.append(helper.make_node('Cast',['idx11f'],['idx11'],to=TP.FLOAT16))        # (1,1,11,11) f16

# shifted: 9-channel shift conv on colorgrid (fp16)
shiftW=np.zeros((9,1,3,3),dtype=np.float16)
for o,(dr,dc) in enumerate([(dr,dc) for dr in(-1,0,1) for dc in(-1,0,1)]):
    # channel o reads colorgrid at offset (dr,dc): kernel picks that tap.
    shiftW[o,0,1+dr,1+dc]=1.0
ci('shiftW', shiftW, TP.FLOAT16)
nodes.append(helper.make_node('Conv',['idx11','shiftW'],['shifted'],kernel_shape=[3,3],pads=[1,1,1,1]))  # (1,9,11,11) f16

# five = channel 5 of input, region 11x11, fp16
ci('fst',[0,5,0,0],TP.INT64); ci('fen',[1,6,11,11],TP.INT64); ci('fax',[0,1,2,3],TP.INT64)
nodes.append(helper.make_node('Slice',['input','fst','fen','fax'],['five11f']))  # (1,1,11,11) f32
nodes.append(helper.make_node('Cast',['five11f'],['five'],to=TP.FLOAT16))

nodes.append(helper.make_node('Mul',['shifted','five'],['masked']))  # (1,9,11,11) f16
nodes.append(helper.make_node('ReduceMax',['masked'],['vals'],axes=[2,3],keepdims=1))  # (1,9,1,1)
ci('m3sh',[1,1,3,3],TP.INT64)
nodes.append(helper.make_node('Reshape',['vals','m3sh'],['m3f']))  # (1,1,3,3) f16
nodes.append(helper.make_node('Cast',['m3f'],['m3'],to=TP.INT32))
ci('rng', np.arange(10,dtype=np.int32).reshape(1,10,1,1), TP.INT32)
nodes.append(helper.make_node('Equal',['m3','rng'],['eq3']))  # (1,10,3,3) bool
nodes.append(helper.make_node('Cast',['eq3'],['eq3f'],to=TP.FLOAT16))  # (1,10,3,3)
nodes.append(helper.make_node('Pad',['eq3f'],['output'],mode='constant',pads=[0,0,0,0,0,0,27,27],value=0.0))

g=helper.make_graph(nodes,'t022',
    [helper.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])],
    [helper.make_tensor_value_info('output',TP.FLOAT16,[1,10,30,30])], inits)
m=helper.make_model(g, opset_imports=[helper.make_opsetid('',10)])
m.ir_version=6
onnx.save(m, OUT)
print('saved', OUT)
mem,params,tot,wrong=L.cost_and_verify(OUT,22)
print(f'mem={mem} params={params} cost={tot} wrong={wrong}')
