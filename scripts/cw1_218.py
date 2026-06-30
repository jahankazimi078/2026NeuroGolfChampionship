"""Conv-free index-based rebuild of task218.
Rule: crop to non-zero bbox, then collapse consecutive duplicate rows and
consecutive duplicate columns (block downscale by color change).
Signature-based dedup (mirrors the row/col-hash trick of the current model
but conv-free): a per-row and per-col scalar hash collapses comparisons to
(30,1)/(1,30) tensors, then selection matrices Sr,Sc do the gather, and
core = Sr @ E @ Sc.  No Conv float maps, no 10-channel intermediates; the
final one-hot is written straight to the FREE 'output' tensor.
"""
import sys, json, numpy as np, onnx, tempfile, os
from onnx import helper as H, TensorProto as TP
import onnxruntime as ort
ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT + '/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U

_T = {np.dtype('int64'): TP.INT64, np.dtype('float32'): TP.FLOAT,
      np.dtype('int32'): TP.INT32, np.dtype('bool'): TP.BOOL}

def C(name, arr, dt):
    arr = np.asarray(arr, dtype=dt)
    return H.make_tensor(name, _T[arr.dtype], list(arr.shape), arr.flatten().tolist())

def build():
    n = []; init = []
    # color index grid (reads FREE input); keep one int64 -> float copy only
    n.append(H.make_node('ArgMax', ['input'], ['amax'], axis=1, keepdims=0))  # (1,30,30) i64
    n.append(H.make_node('Cast', ['amax'], ['amaxf'], to=TP.FLOAT))
    n.append(H.make_node('Reshape', ['amaxf', 's3030'], ['cidxf']))  # (30,30) f32
    init.append(C('s3030', [30, 30], 'int64'))
    # presence (any one-hot channel)
    n.append(H.make_node('ReduceSum', ['input'], ['psum'], axes=[1], keepdims=0))  # (1,30,30)
    n.append(H.make_node('Reshape', ['psum', 's3030'], ['psum2']))
    n.append(H.make_node('Greater', ['psum2', 'zf'], ['pres']))
    init.append(C('zf', [0.0], 'float32'))
    n.append(H.make_node('Greater', ['cidxf', 'zf'], ['nz']))
    n.append(H.make_node('And', ['pres', 'nz'], ['emask']))
    n.append(H.make_node('Cast', ['emask'], ['emaskf'], to=TP.FLOAT))
    n.append(H.make_node('Add', ['cidxf', 'onef'], ['cp1']))
    init.append(C('onef', [1.0], 'float32'))
    n.append(H.make_node('Mul', ['cp1', 'emaskf'], ['E']))   # (30,30) value=color+1 else 0

    # ---- row/col hashes (collapse comparison to vectors) ----
    # weights: distinct per position so equal hash <=> equal row (values 0..10, base 11)
    wcol = (11.0 ** np.arange(30)).astype(np.float64)   # may overflow float32; use modest base
    # use base 11 but cap by float32 precision: 11^9 ~ 2.4e9 fits f32 exactly? no. use random-ish ints.
    rng = np.random.RandomState(0)
    wcol = rng.randint(1, 9973, size=30).astype(np.float32)
    wrow = rng.randint(1, 9973, size=30).astype(np.float32)
    init.append(C('wcol', wcol.reshape(30, 1), 'float32'))   # (30,1)
    init.append(C('wrow', wrow.reshape(1, 30), 'float32'))   # (1,30)
    # row hash (30,1) = E @ wcol ; col hash (1,30) = wrow @ E
    n.append(H.make_node('MatMul', ['E', 'wcol'], ['rhash']))   # (30,1)
    n.append(H.make_node('MatMul', ['wrow', 'E'], ['chash']))   # (1,30)
    # presence per row/col
    n.append(H.make_node('ReduceMax', ['emaskf'], ['rowpres'], axes=[1], keepdims=1))  # (30,1)
    n.append(H.make_node('ReduceMax', ['emaskf'], ['colpres'], axes=[0], keepdims=1))  # (1,30)

    # ROW lead: differs from previous row hash
    n.append(H.make_node('Slice', ['rhash', 'z1', 'c29', 'z1', 'one1'], ['rhtop']))  # (29,1)
    init += [C('z1', [0], 'int64'), C('c29', [29], 'int64'), C('one1', [1], 'int64')]
    n.append(H.make_node('Concat', ['sent1', 'rhtop'], ['rhup'], axis=0))  # (30,1)
    init.append(C('sent1', [[-1.0]], 'float32'))
    n.append(H.make_node('Equal', ['rhash', 'rhup'], ['rsame']))
    n.append(H.make_node('Cast', ['rsame'], ['rsamef'], to=TP.FLOAT))
    n.append(H.make_node('Sub', ['onef', 'rsamef'], ['rdiff']))
    n.append(H.make_node('Mul', ['rowpres', 'rdiff'], ['rowlead']))  # (30,1)
    n.append(H.make_node('CumSum', ['rowlead', 'ax0'], ['rcs']))     # (30,1)
    init.append(C('ax0', [0], 'int64'))
    n.append(H.make_node('Reshape', ['rcs', 's1_30'], ['rcsrow']))   # (1,30)
    init.append(C('s1_30', [1, 30], 'int64'))
    n.append(H.make_node('Equal', ['rcsrow', 'idx30'], ['rcsmatch']))  # (30,30)[k,r]
    init.append(C('idx30', np.arange(1, 31).reshape(30, 1), 'float32'))
    n.append(H.make_node('Cast', ['rcsmatch'], ['rcsmatchf'], to=TP.FLOAT))
    n.append(H.make_node('Reshape', ['rowlead', 's1_30'], ['rlrow']))  # (1,30)
    n.append(H.make_node('Mul', ['rcsmatchf', 'rlrow'], ['Sr']))      # (30,30)[k_out,r_in]

    # COL lead
    n.append(H.make_node('Slice', ['chash', 'z1', 'c29', 'one1c', 'one1'], ['chleft']))  # (1,29)
    init.append(C('one1c', [1], 'int64'))
    n.append(H.make_node('Concat', ['sent1c', 'chleft'], ['chlf'], axis=1))  # (1,30)
    init.append(C('sent1c', [[-1.0]], 'float32'))
    n.append(H.make_node('Equal', ['chash', 'chlf'], ['csame']))
    n.append(H.make_node('Cast', ['csame'], ['csamef'], to=TP.FLOAT))
    n.append(H.make_node('Sub', ['onef', 'csamef'], ['cdiff']))
    n.append(H.make_node('Mul', ['colpres', 'cdiff'], ['collead']))   # (1,30)
    n.append(H.make_node('CumSum', ['collead', 'ax1'], ['ccs']))      # (1,30)
    init.append(C('ax1', [1], 'int64'))
    n.append(H.make_node('Reshape', ['ccs', 's30_1'], ['ccscol']))    # (30,1)
    init.append(C('s30_1', [30, 1], 'int64'))
    n.append(H.make_node('Equal', ['ccscol', 'idx30c'], ['ccsmatch']))  # (30,30)[c_in,k_out]
    init.append(C('idx30c', np.arange(1, 31).reshape(1, 30), 'float32'))
    n.append(H.make_node('Cast', ['ccsmatch'], ['ccsmatchf'], to=TP.FLOAT))
    n.append(H.make_node('Reshape', ['collead', 's30_1'], ['clcol']))  # (30,1)
    n.append(H.make_node('Mul', ['ccsmatchf', 'clcol'], ['Sc']))      # (30,30)[c_in,k_out]

    # core = Sr @ E @ Sc
    n.append(H.make_node('MatMul', ['Sr', 'E'], ['SrE']))    # (30,30)
    n.append(H.make_node('MatMul', ['SrE', 'Sc'], ['core']))  # (30,30) value=color+1

    # one-hot output to FREE 'output'
    n.append(H.make_node('Reshape', ['core', 's1_1_3030'], ['core4']))
    init.append(C('s1_1_3030', [1, 1, 30, 30], 'int64'))
    n.append(H.make_node('Equal', ['core4', 'palette'], ['output']))  # (1,10,30,30) bool
    init.append(C('palette', np.arange(1, 11).reshape(1, 10, 1, 1), 'float32'))

    inp = H.make_tensor_value_info('input', TP.FLOAT, [1, 10, 30, 30])
    out = H.make_tensor_value_info('output', TP.BOOL, [1, 10, 30, 30])
    g = H.make_graph(n, 'task218', [inp], [out], init)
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
    path = out_dir + '/task218.onnx'
    m = build()
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, path)
    w = verify(path, 218)
    mem, params = score(path, 218)
    print(f'task218: wrong={w} mem={mem} params={params} cost={None if mem is None else mem+params}')
