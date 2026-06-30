import numpy as np, onnx
from onnx import helper, TensorProto as TP
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
def t(name, dt, arr):
    a=np.array(arr); return helper.make_tensor(name, dt, a.shape, a.flatten().tolist())
nodes=[]; inits=[]; vis=[]
def vi(name, dt, shape): vis.append(helper.make_tensor_value_info(name, dt, shape))

# collapse one-hot -> color grid (Conv 1x1, float peak 3600), cast uint8 900
inits.append(t('cw', TP.FLOAT, np.arange(10,dtype=np.float32).reshape(1,10,1,1)))
nodes.append(helper.make_node('Conv',['input','cw'],['cf'],kernel_shape=[1,1])); vi('cf', TP.FLOAT, [1,1,30,30])
nodes.append(helper.make_node('Cast',['cf'],['idx'],to=TP.UINT8)); vi('idx', TP.UINT8, [1,1,30,30])

# per-color presence-count: f16 mask, ReduceSum. Use channel-stacked masks (1,9,30,30).
# rng1..9 as (1,9,1,1)
inits.append(t('rng9', TP.UINT8, np.arange(1,10,dtype=np.uint8).reshape(1,9,1,1)))
nodes.append(helper.make_node('Equal',['idx','rng9'],['masks']))  # broadcast (1,9,30,30) bool
vi('masks', TP.BOOL, [1,9,30,30])
nodes.append(helper.make_node('Cast',['masks'],['masksf'],to=TP.FLOAT16)); vi('masksf', TP.FLOAT16, [1,9,30,30])
nodes.append(helper.make_node('ReduceSum',['masksf','ax23'],['cnt'],keepdims=0)); vi('cnt', TP.FLOAT16, [1,9])
inits.append(t('ax23', TP.INT64, [2,3]))
# absent(count==0)->big
inits.append(t('z0', TP.FLOAT16, 0.0)); inits.append(t('big9', TP.FLOAT16, [[9999.0]*9]))
nodes.append(helper.make_node('Equal',['cnt','z0'],['isz'])); vi('isz', TP.BOOL, [1,9])
nodes.append(helper.make_node('Where',['isz','big9','cnt'],['cadj'])); vi('cadj', TP.FLOAT16, [1,9])
nodes.append(helper.make_node('ArgMin',['cadj'],['amin'],axis=1,keepdims=0)); vi('amin', TP.INT64, [1])
inits.append(t('pal9', TP.UINT8, np.arange(1,10,dtype=np.uint8)))
nodes.append(helper.make_node('Gather',['pal9','amin'],['M'],axis=0)); vi('M', TP.UINT8, [1])

# mark mask, row/col presence, line, outidx
nodes.append(helper.make_node('Equal',['idx','M'],['mark'])); vi('mark', TP.BOOL, [1,1,30,30])
nodes.append(helper.make_node('Cast',['mark'],['marku'],to=TP.UINT8)); vi('marku', TP.UINT8, [1,1,30,30])
nodes.append(helper.make_node('ReduceMax',['marku'],['rowhas'],axes=[3],keepdims=1)); vi('rowhas', TP.UINT8, [1,1,30,1])
nodes.append(helper.make_node('ReduceMax',['marku'],['colhas'],axes=[2],keepdims=1)); vi('colhas', TP.UINT8, [1,1,1,30])
nodes.append(helper.make_node('Max',['rowhas','colhas'],['line'])); vi('line', TP.UINT8, [1,1,30,30])
nodes.append(helper.make_node('Cast',['line'],['lineb'],to=TP.BOOL)); vi('lineb', TP.BOOL, [1,1,30,30])
inits.append(t('zg', TP.UINT8, [[[[0]]]]))
nodes.append(helper.make_node('Where',['lineb','M','zg'],['outidx'])); vi('outidx', TP.UINT8, [1,1,30,30])

inits.append(t('rng', TP.UINT8, np.arange(10,dtype=np.uint8).reshape(1,10,1,1)))
nodes.append(helper.make_node('Equal',['outidx','rng'],['output']))

g=helper.make_graph(nodes,'t161',
    [helper.make_tensor_value_info('input',TP.FLOAT,[1,10,30,30])],
    [helper.make_tensor_value_info('output',TP.BOOL,[1,10,30,30])],
    inits, value_info=vis)
m=helper.make_model(g, opset_imports=[helper.make_operatorsetid("",13)]); m.ir_version=7
onnx.checker.check_model(m, full_check=True)
import os; os.makedirs(f'{ROOT}/data/processed/campaign_w2_G/models',exist_ok=True)
onnx.save(m, f'{ROOT}/data/processed/campaign_w2_G/models/task161.onnx'); print("saved")
