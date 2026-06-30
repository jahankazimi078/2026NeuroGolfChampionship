"""Conv-free index-based rebuild of task346.
Rule: output (1x1) the colour of the unique cell whose 8 neighbours are all
one uniform NON-zero colour different from the cell itself (a 3x3 frame with a
different-coloured centre).
Conv-free: build a single-channel uint8 index grid (Conv input->1ch is the only
read of the free input), then detect the frame via Slice-shifted neighbour grids
+ Equal (no ring Conv float maps).  Sum the picked centre to a scalar and emit a
1x1 one-hot at the FREE output.
"""
import sys, json, numpy as np, onnx, tempfile, os
from onnx import helper as H, TensorProto as TP
import onnxruntime as ort
ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT + '/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

_T = {np.dtype('int64'): TP.INT64, np.dtype('float32'): TP.FLOAT,
      np.dtype('int32'): TP.INT32, np.dtype('bool'): TP.BOOL,
      np.dtype('uint8'): TP.UINT8}

def C(name, arr, dt):
    arr = np.asarray(arr, dtype=dt)
    return H.make_tensor(name, _T[arr.dtype], list(arr.shape), arr.flatten().tolist())

def sl(name, data, r0, r1, c0, c1):
    # opset10 Slice with starts/ends/axes inputs
    return H.make_node('Slice', [data, name + '_s', name + '_e', 'ax23'], [name])

def build():
    n = []; init = []
    init.append(C('ax23', [2, 3], 'int64'))
    # index grid via single Conv (free input -> 1 channel), Cast to uint8
    colorW = np.arange(10).reshape(1, 10, 1, 1).astype(np.float32)
    init.append(C('colorW', colorW, 'float32'))
    n.append(H.make_node('Conv', ['input', 'colorW'], ['idxF']))  # (1,1,30,30) f32
    n.append(H.make_node('Cast', ['idxF'], ['G'], to=TP.UINT8))   # (1,1,30,30) u8

    # 8 neighbour slices over the interior (rows 1..28, cols 1..28) -> (1,1,28,28)
    defs = {
        'c':  (1, 29, 1, 29),
        'nw': (0, 28, 0, 28), 'nn': (0, 28, 1, 29), 'ne': (0, 28, 2, 30),
        'ww': (1, 29, 0, 28),                       'ee': (1, 29, 2, 30),
        'sw': (2, 30, 0, 28), 'ss': (2, 30, 1, 29), 'se': (2, 30, 2, 30),
    }
    for name, (r0, r1, c0, c1) in defs.items():
        init.append(C(name + '_s', [r0, c0], 'int64'))
        init.append(C(name + '_e', [r1, c1], 'int64'))
        n.append(sl(name, 'G', r0, r1, c0, c1))

    # uniformity: all 8 == nw  (chain of Equal + And)
    ring = ['nn', 'ne', 'ww', 'ee', 'sw', 'ss', 'se']
    prev = None
    for i, r in enumerate(ring):
        eqn = f'eq_{r}'
        n.append(H.make_node('Equal', [r, 'nw'], [eqn]))
        if prev is None:
            prev = eqn
        else:
            an = f'and_{i}'
            n.append(H.make_node('And', [prev, eqn], [an]))
            prev = an
    same = prev  # all 8 neighbours equal nw
    # nw != 0
    n.append(H.make_node('Cast', ['nw'], ['nwF'], to=TP.FLOAT))
    init.append(C('zf', [0.0], 'float32'))
    n.append(H.make_node('Greater', ['nwF', 'zf'], ['nw_nz']))
    # c != 0  and  c != nw
    n.append(H.make_node('Cast', ['c'], ['cF'], to=TP.FLOAT))
    n.append(H.make_node('Greater', ['cF', 'zf'], ['c_nz']))
    n.append(H.make_node('Equal', ['c', 'nw'], ['c_eq_nw']))
    n.append(H.make_node('Not', ['c_eq_nw'], ['c_ne_nw']))
    n.append(H.make_node('And', [same, 'nw_nz'], ['m1']))
    n.append(H.make_node('And', ['m1', 'c_nz'], ['m2']))
    n.append(H.make_node('And', ['m2', 'c_ne_nw'], ['M']))
    # picked center value
    n.append(H.make_node('Where', ['M', 'cF', 'zf'], ['picked']))  # (1,1,28,28)
    n.append(H.make_node('ReduceSum', ['picked'], ['val'], axes=[2, 3], keepdims=1))  # (1,1,1,1)
    # one-hot 1x1 over 10 channels, then pad to 30x30
    n.append(H.make_node('Equal', ['val', 'arange10'], ['hotb']))  # (1,10,1,1) bool
    init.append(C('arange10', np.arange(10).reshape(1, 10, 1, 1), 'float32'))
    n.append(H.make_node('Cast', ['hotb'], ['hotu8'], to=TP.UINT8))  # tiny (1,10,1,1)
    n.append(H.make_node('Pad', ['hotu8', 'pads'], ['output']))  # (1,10,30,30) u8
    init.append(C('pads', [0, 0, 0, 0, 0, 0, 29, 29], 'int64'))

    inp = H.make_tensor_value_info('input', TP.FLOAT, [1, 10, 30, 30])
    out = H.make_tensor_value_info('output', TP.UINT8, [1, 10, 30, 30])
    g = H.make_graph(n, 'task346', [inp], [out], init)
    m = H.make_model(g, opset_imports=[H.make_opsetid('', 12)])
    m.ir_version = 7
    return m


def score(path, N):
    ex = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))
    san = U.sanitize_model(onnx.load(path))
    opts = ort.SessionOptions(); opts.enable_profiling = True
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    tmpd = tempfile.mkdtemp(); opts.profile_file_prefix = os.path.join(tmpd, 'prof')
    sess = ort.InferenceSession(san.SerializeToString(), opts)
    for e in ex['train'] + ex['test'] + ex['arc-gen']:
        b = U.convert_to_numpy(e)
        if b is None: continue
        sess.run(None, {'input': b['input']})
    trace = sess.end_profiling()
    return U.calculate_memory(san, trace), U.calculate_params(san)


def verify(path, N):
    ex = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))
    san = U.sanitize_model(onnx.load(path))
    opts = ort.SessionOptions(); opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(san.SerializeToString(), opts)
    _, w1, _ = U.verify_subset(sess, ex['train'] + ex['test'])
    _, w2, _ = U.verify_subset(sess, ex['arc-gen'])
    return w1 + w2


if __name__ == '__main__':
    out_dir = ROOT + '/data/processed/campaign_w1_f/models'
    os.makedirs(out_dir, exist_ok=True)
    path = out_dir + '/task346.onnx'
    m = build()
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, path)
    w = verify(path, 346)
    mem, params = score(path, 346)
    print(f'task346: wrong={w} mem={mem} params={params} cost={None if mem is None else mem+params}')
