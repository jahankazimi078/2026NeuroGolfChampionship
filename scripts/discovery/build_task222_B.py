import numpy as np, onnx, os
from onnx import helper, TensorProto as T

def C(name, arr):
    dt = {np.dtype('float32'):T.FLOAT, np.dtype('int64'):T.INT64,
          np.dtype('bool'):T.BOOL, np.dtype('uint8'):T.UINT8,
          np.dtype('float16'):T.FLOAT16, np.dtype('int32'):T.INT32}[arr.dtype]
    return helper.make_tensor(name, dt, arr.shape, arr.flatten().tolist())

nodes, inits, vis = [], [], []

# --- initializers ---
inits.append(C('cw', np.arange(10, dtype=np.float32).reshape(1,10,1,1)))
inits.append(C('rs', np.array([0,0,1,1], dtype=np.int64)))
inits.append(C('re', np.array([1,1,15,15], dtype=np.int64)))
inits.append(C('nine', np.array(9, dtype=np.uint8)))
inits.append(C('eighteen', np.array(18, dtype=np.uint8)))
inits.append(C('zero', np.array(0, dtype=np.uint8)))
inits.append(C('pad16', np.array([0,0,1,1,0,0,1,1], dtype=np.int64)))   # 14x14 -> 16x16, border ring = 0 (background)
inits.append(C('pad30', np.array([0,0,0,0,0,0,14,14], dtype=np.int64))) # 16x16 -> 30x30, beyond-grid filled with sv
inits.append(C('zerofill', np.array(0, dtype=np.uint8)))
inits.append(C('sv', np.array(255, dtype=np.uint8)))  # matches no level -> all channels 0 (expected beyond-grid)
inits.append(C('levels', np.arange(10, dtype=np.uint8).reshape(1,10,1,1)))

def vi(name, dt, shape):
    vis.append(helper.make_tensor_value_info(name, dt, shape))

# --- color index extraction ---
nodes.append(helper.make_node('Conv', ['input','cw'], ['codef']))
vi('codef', T.FLOAT, [1,1,30,30])
nodes.append(helper.make_node('Slice', ['codef','rs','re'], ['code32']))
vi('code32', T.FLOAT, [1,1,14,14])
nodes.append(helper.make_node('Cast', ['code32'], ['code'], to=T.UINT8))
vi('code', T.UINT8, [1,1,14,14])
nodes.append(helper.make_node('Sub', ['nine','code'], ['comp']))
vi('comp', T.UINT8, [1,1,14,14])

# --- three monochromatic-rectangle detectors ---
# (kernel, dilation-pads, reduced-shape)
groups = [
    ('a', [2,5], [1,4,1,4], (13,10)),
    ('b', [3,3], [2,2,2,2], (12,12)),
    ('c', [5,2], [4,1,4,1], (10,13)),
]
spf_names = []
for tag, k, dpads, (rh, rw) in groups:
    mx, nm, e, f, spf = (f'mx_{tag}', f'nm_{tag}', f'e_{tag}', f'f_{tag}', f'spf_{tag}')
    nodes.append(helper.make_node('MaxPool', ['code'], [mx], kernel_shape=k))
    vi(mx, T.UINT8, [1,1,rh,rw])
    nodes.append(helper.make_node('MaxPool', ['comp'], [nm], kernel_shape=k))
    vi(nm, T.UINT8, [1,1,rh,rw])
    # e = max(code)+max(9-code) ; ==9 iff window monochromatic
    nodes.append(helper.make_node('Add', [mx, nm], [e]))
    vi(e, T.UINT8, [1,1,rh,rw])
    # f = 18 - e in 0..9 ; ==9 iff monochromatic
    nodes.append(helper.make_node('Sub', ['eighteen', e], [f]))
    vi(f, T.UINT8, [1,1,rh,rw])
    # dilate detection back to 14x14; spf==9 iff cell covered by a k-block
    nodes.append(helper.make_node('MaxPool', [f], [spf], kernel_shape=k, pads=dpads))
    vi(spf, T.UINT8, [1,1,14,14])
    spf_names.append(spf)

# --- combine + mask + place ---
nodes.append(helper.make_node('Max', spf_names, ['F']))
vi('F', T.UINT8, [1,1,14,14])
nodes.append(helper.make_node('Equal', ['F','nine'], ['covered']))
vi('covered', T.BOOL, [1,1,14,14])
nodes.append(helper.make_node('Where', ['covered','code','zero'], ['cgu']))
vi('cgu', T.UINT8, [1,1,14,14])
nodes.append(helper.make_node('Pad', ['cgu','pad16','zerofill'], ['cg16']))
vi('cg16', T.UINT8, [1,1,16,16])
nodes.append(helper.make_node('Pad', ['cg16','pad30','sv'], ['cg30']))
vi('cg30', T.UINT8, [1,1,30,30])
nodes.append(helper.make_node('Equal', ['cg30','levels'], ['output']))

g = helper.make_graph(nodes, 'task222B',
    [helper.make_tensor_value_info('input', T.FLOAT, [1,10,30,30])],
    [helper.make_tensor_value_info('output', T.BOOL, [1,10,30,30])],
    inits, value_info=vis)
m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)])
m.ir_version = 8
out = 'data/processed/iter_golf_B/models/task222.onnx'
os.makedirs(os.path.dirname(out), exist_ok=True)
onnx.save(m, out)
print('saved', out)
onnx.checker.check_model(m)
import onnx.shape_inference as si
si.infer_shapes(m, strict_mode=True)
print('shape-inference OK')
