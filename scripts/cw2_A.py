"""Wave-2 cluster A re-derivations (self-contained): tasks 39, 141, 193, 329, 22.
Conv-free / index-based minimal opset-13 models; uint8/bool/float16 intermediates.
Emits to data/processed/campaign_w2_A/models/. Includes own validation.
"""
import sys, os, json, math, tempfile
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto as TP, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path.insert(0, f'{ROOT}/data/raw/neurogolf-2026/neurogolf_utils')
import neurogolf_utils as U
OUT = f'{ROOT}/data/processed/campaign_w2_A/models'
os.makedirs(OUT, exist_ok=True)


def K(name, arr):
    return numpy_helper.from_array(np.asarray(arr), name)


def model(nodes, inits, out_dtype=TP.BOOL):
    inp = helper.make_tensor_value_info('input', TP.FLOAT, [1, 10, 30, 30])
    out = helper.make_tensor_value_info('output', out_dtype, [1, 10, 30, 30])
    g = helper.make_graph(nodes, 'g', [inp], [out], inits)
    m = helper.make_model(g, opset_imports=[helper.make_operatorsetid("", 13)])
    m.ir_version = 7
    return m


def load(N):
    return json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task{N:03d}.json'))


def score(path, N):
    ex = load(N)
    san = U.sanitize_model(onnx.load(path))
    opts = ort.SessionOptions()
    opts.enable_profiling = True
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    d = tempfile.mkdtemp(); opts.profile_file_prefix = os.path.join(d, 'p')
    s = ort.InferenceSession(san.SerializeToString(), opts)
    r1, w1, _ = U.verify_subset(s, ex['train'] + ex['test'])
    r2, w2, _ = U.verify_subset(s, ex['arc-gen'])
    mem, params = U.score_network(san, s.end_profiling())
    return w1 + w2, mem, params


def pts(mem, params):
    return max(1.0, 25.0 - math.log(max(1.0, mem + params)))


# ---- shared front-end: collapse one-hot -> uint8 idx (1,1,30,30) ----
def collapse(nodes, inits):
    inits.append(K('cw', np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)))
    nodes.append(helper.make_node('Conv', ['input', 'cw'], ['cg_f'], kernel_shape=[1, 1]))
    nodes.append(helper.make_node('Cast', ['cg_f'], ['idx'], to=TP.UINT8))
    return 'idx'  # (1,1,30,30) uint8


# ---- shared back-end: uint8 idx (1,1,30,30) -> one-hot bool output ----
# Padding / out-of-grid cells must be ALL-FALSE (convert_to_numpy leaves them zero),
# NOT channel-0=1. So caller passes idx already set to 255 (out of 0..9 range) at every
# cell that lies outside the true output grid; Equal(idx,rng) is then all-False there.
def emit(nodes, inits, idx):
    inits.append(K('rng10', np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)))
    nodes.append(helper.make_node('Equal', [idx, 'rng10'], ['output']))


# Validity mask (1,1,30,30) bool: True inside the true input grid, False in padding.
# presence over ALL 10 channels (Conv ones) = 1 inside grid, 0 in zero-padding.
def valid_mask(nodes, inits, name='valid'):
    inits.append(K('onesw', np.ones((1, 10, 1, 1), np.float32)))
    nodes.append(helper.make_node('Conv', ['input', 'onesw'], ['valid_f'], kernel_shape=[1, 1]))
    inits.append(K('zf', np.array(0.0, np.float32)))
    nodes.append(helper.make_node('Greater', ['valid_f', 'zf'], [name]))  # (1,1,30,30) bool
    return name


# ===================================================================== 39
# 10x10 input; bbox top-left (r0,c0); output = g[r0:r0+3, c0:c0+3] at top-left.
# r0 = first row with any nonzero; c0 = first col with any nonzero.
# Shift grid up by r0 / left by c0 via Gather with clamped index ranges, then mask
# to top-left 3x3 (rest -> 0 -> color 0).
def build_39():
    nodes, inits = [], []
    W = 10  # input is fixed 10x10; work entirely on a (1,1,10,10) region.
    # collapse only the 10x10 region: slice input -> (1,10,10,10), conv -> (1,1,10,10).
    inits.append(K('si', np.array([0, 0], np.int64)))
    inits.append(K('ei', np.array([W, W], np.int64)))
    inits.append(K('ai', np.array([2, 3], np.int64)))
    nodes.append(helper.make_node('Slice', ['input', 'si', 'ei', 'ai'], ['in10']))  # (1,10,10,10)
    inits.append(K('cw', np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)))
    nodes.append(helper.make_node('Conv', ['in10', 'cw'], ['cg_f'], kernel_shape=[1, 1]))  # (1,1,10,10) f32 400B
    nodes.append(helper.make_node('Cast', ['cg_f'], ['idx'], to=TP.UINT8))  # (1,1,10,10) 100B
    inits.append(K('zu0', np.array(0, np.uint8)))
    nodes.append(helper.make_node('Greater', ['idx', 'zu0'], ['pres_b']))  # (1,1,10,10) bool
    nodes.append(helper.make_node('Cast', ['pres_b'], ['pres_h'], to=TP.FLOAT16))  # 200B
    inits.append(K('ax3', np.array([3], np.int64)))
    inits.append(K('ax2', np.array([2], np.int64)))
    nodes.append(helper.make_node('ReduceSum', ['pres_h', 'ax3'], ['rowsum'], keepdims=0))  # (1,1,10) f16
    nodes.append(helper.make_node('ReduceSum', ['pres_h', 'ax2'], ['colsum'], keepdims=0))
    inits.append(K('zh', np.array(0, np.float16)))
    nodes.append(helper.make_node('Greater', ['rowsum', 'zh'], ['rmask']))
    nodes.append(helper.make_node('Greater', ['colsum', 'zh'], ['cmask']))
    nodes.append(helper.make_node('Cast', ['rmask'], ['rmask_i'], to=TP.INT32))
    nodes.append(helper.make_node('Cast', ['cmask'], ['cmask_i'], to=TP.INT32))
    inits.append(K('decw', (W - np.arange(W)).astype(np.int32).reshape(1, 1, W)))
    nodes.append(helper.make_node('Mul', ['rmask_i', 'decw'], ['rw']))
    nodes.append(helper.make_node('Mul', ['cmask_i', 'decw'], ['colw']))
    nodes.append(helper.make_node('ArgMax', ['rw'], ['r0'], axis=2, keepdims=1))  # (1,1,1) int64
    nodes.append(helper.make_node('ArgMax', ['colw'], ['c0'], axis=2, keepdims=1))
    inits.append(K('ar', np.arange(W, dtype=np.int64).reshape(W)))
    inits.append(K('sc', np.array([1], np.int64)))
    nodes.append(helper.make_node('Reshape', ['r0', 'sc'], ['r0s']))
    nodes.append(helper.make_node('Reshape', ['c0', 'sc'], ['c0s']))
    nodes.append(helper.make_node('Add', ['ar', 'r0s'], ['ridx0']))  # (10,) int64
    nodes.append(helper.make_node('Add', ['ar', 'c0s'], ['cidx0']))
    inits.append(K('cmin', np.array(0, np.int64)))
    inits.append(K('cmax', np.array(W - 1, np.int64)))
    nodes.append(helper.make_node('Clip', ['ridx0', 'cmin', 'cmax'], ['ridx']))
    nodes.append(helper.make_node('Clip', ['cidx0', 'cmin', 'cmax'], ['cidx']))
    nodes.append(helper.make_node('Gather', ['idx', 'ridx'], ['gr'], axis=2))  # (1,1,10,10)
    nodes.append(helper.make_node('Gather', ['gr', 'cidx'], ['shifted'], axis=3))
    inits.append(K('s33', np.array([0, 0], np.int64)))
    inits.append(K('e33', np.array([3, 3], np.int64)))
    inits.append(K('a23', np.array([2, 3], np.int64)))
    nodes.append(helper.make_node('Slice', ['shifted', 's33', 'e33', 'a23'], ['crop']))  # (1,1,3,3)
    inits.append(K('pads39', np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64)))
    inits.append(K('p255', np.array(255, np.uint8)))
    nodes.append(helper.make_node('Pad', ['crop', 'pads39', 'p255'], ['outidx']))  # (1,1,30,30)
    emit(nodes, inits, 'outidx')
    return model(nodes, inits)


# ===================================================================== 329
# Keep only the middle column (index floor(W/2)) of the WxW grid; zero the rest.
# W = true grid width = max over rows of (#present cells in row). Work on a 9x9 slice
# (max width observed is 9). Single 2-channel conv yields color grid + presence.
def build_329():
    nodes, inits = [], []
    inits.append(K('si', np.array([0, 0], np.int64)))
    inits.append(K('ei', np.array([9, 9], np.int64)))
    inits.append(K('ai', np.array([2, 3], np.int64)))
    nodes.append(helper.make_node('Slice', ['input', 'si', 'ei', 'ai'], ['in9']))  # (1,10,9,9) f32 3240B
    # color via 1x1 conv [0..9]; presence via ReduceSum over channels (one-hot sums to
    # 1 inside grid, 0 in zero-padding).
    inits.append(K('cw', np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)))
    nodes.append(helper.make_node('Conv', ['in9', 'cw'], ['col_f'], kernel_shape=[1, 1]))  # (1,1,9,9) f32
    inits.append(K('ax1', np.array([1], np.int64)))
    nodes.append(helper.make_node('ReduceSum', ['in9', 'ax1'], ['pres_f'], keepdims=1))  # (1,1,9,9) f32
    nodes.append(helper.make_node('Cast', ['col_f'], ['idx9'], to=TP.UINT8))  # (1,1,9,9) uint8
    # W = max over rows of row-width; row-width = ReduceSum(pres over cols, axis3).
    inits.append(K('ax3', np.array([3], np.int64)))
    nodes.append(helper.make_node('ReduceSum', ['pres_f', 'ax3'], ['rw'], keepdims=1))  # (1,1,9,1) f32
    nodes.append(helper.make_node('ReduceMax', ['rw'], ['Wf'], keepdims=1))  # (1,1,1,1) f32
    inits.append(K('halfc', np.array(0.5, np.float32)))
    nodes.append(helper.make_node('Mul', ['Wf', 'halfc'], ['halff']))
    nodes.append(helper.make_node('Floor', ['halff'], ['midf']))  # middle col index as f32
    nodes.append(helper.make_node('Cast', ['midf'], ['mid'], to=TP.UINT8))  # scalar-ish (1,1,1,1)
    # column-index grid (1,1,1,9) uint8; keep mask = (colidx == mid)
    inits.append(K('colidx', np.arange(9, dtype=np.uint8).reshape(1, 1, 1, 9)))
    nodes.append(helper.make_node('Equal', ['colidx', 'mid'], ['keep']))  # (1,1,1,9) bool -> broadcast
    # presence mask (within grid) as bool to know which cells are valid
    inits.append(K('zf', np.array(0.0, np.float32)))
    nodes.append(helper.make_node('Greater', ['pres_f', 'zf'], ['valid9']))  # (1,1,9,9) bool
    # in-grid: kept column -> color idx9, other in-grid cells -> color 0.
    inits.append(K('u0', np.array(0, np.uint8)))
    nodes.append(helper.make_node('Where', ['keep', 'idx9', 'u0'], ['ingrid']))  # (1,1,9,9) uint8
    # padding (out of grid) -> 255 (all-False); in-grid keeps 'ingrid'.
    inits.append(K('u255', np.array(255, np.uint8)))
    nodes.append(helper.make_node('Where', ['valid9', 'ingrid', 'u255'], ['idxsel']))  # (1,1,9,9) uint8
    # one-hot on 9x9 (810B bool), then pad the one-hot to 30x30 as the FREE output.
    inits.append(K('rng10', np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)))
    nodes.append(helper.make_node('Equal', ['idxsel', 'rng10'], ['oh9']))  # (1,10,9,9) bool
    inits.append(K('pads', np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64)))
    inits.append(K('pf', np.array(False)))
    nodes.append(helper.make_node('Pad', ['oh9', 'pads', 'pf'], ['output']))
    return model(nodes, inits)


# ===================================================================== 141
# Single lit pixel (r0,c0) color col on an NxN grid; output[r,c]=col iff |r-r0|==|c-c0|,
# elsewhere in grid color 0, outside grid all-False. N (grid size) recovered from
# channel-presence (background color-0 cells inside grid set channel0=1).
def build_141():
    nodes, inits = [], []
    # row/col presence (one-hot summed over channels, then over the other spatial axis)
    inits.append(K('ax13', np.array([1, 3], np.int64)))  # reduce ch + cols -> per-row
    inits.append(K('ax12', np.array([1, 2], np.int64)))  # reduce ch + rows -> per-col
    nodes.append(helper.make_node('ReduceSum', ['input', 'ax13'], ['rpres'], keepdims=1))  # (1,1,30,1) f32
    nodes.append(helper.make_node('ReduceSum', ['input', 'ax12'], ['cpres'], keepdims=1))  # (1,1,1,30) f32
    # r0 = argmax of (rpres of the LIT pixel). But background also has presence (color0)!
    # rpres counts present cells per row (=N for in-grid rows, 0 for padding). That does
    # NOT isolate the lit pixel. Need the lit pixel's row from the color (nonzero) channels.
    # nonzero presence per row = reduce over channels 1..9. Use a conv to drop channel 0.
    inits.append(K('nzw', np.concatenate([[0.], np.ones(9)]).astype(np.float32).reshape(1, 10, 1, 1)))
    nodes.append(helper.make_node('Conv', ['input', 'nzw'], ['nz'], kernel_shape=[1, 1]))  # (1,1,30,30) f32 nonzero mask 3600B
    inits.append(K('axc3', np.array([3], np.int64)))
    inits.append(K('axc2', np.array([2], np.int64)))
    nodes.append(helper.make_node('ReduceSum', ['nz', 'axc3'], ['nzr'], keepdims=1))  # (1,1,30,1) lit-row marker
    nodes.append(helper.make_node('ReduceSum', ['nz', 'axc2'], ['nzc'], keepdims=1))  # (1,1,1,30)
    nodes.append(helper.make_node('ArgMax', ['nzr'], ['r0'], axis=2, keepdims=1))  # (1,1,1,1) int64
    nodes.append(helper.make_node('ArgMax', ['nzc'], ['c0'], axis=3, keepdims=1))
    # color of the lit pixel: channel counts = ReduceSum(input over spatial), argmax -> col
    inits.append(K('ax23', np.array([2, 3], np.int64)))
    nodes.append(helper.make_node('ReduceSum', ['input', 'ax23'], ['chc'], keepdims=1))  # (1,10,1,1)
    # but channel 0 (background) dominates! zero it out: multiply chc by mask [0,1..1]
    inits.append(K('chmask', np.concatenate([[0.], np.ones(9)]).astype(np.float32).reshape(1, 10, 1, 1)))
    nodes.append(helper.make_node('Mul', ['chc', 'chmask'], ['chcm']))
    nodes.append(helper.make_node('ArgMax', ['chcm'], ['colL'], axis=1, keepdims=1))  # (1,1,1,1) int64 color
    nodes.append(helper.make_node('Cast', ['colL'], ['col'], to=TP.UINT8))  # (1,1,1,1) uint8
    # diagonal mask: |rangeH - r0| == |rangeW - c0|
    inits.append(K('rangeH', np.arange(30, dtype=np.int64).reshape(1, 1, 30, 1)))
    inits.append(K('rangeW', np.arange(30, dtype=np.int64).reshape(1, 1, 1, 30)))
    nodes.append(helper.make_node('Sub', ['rangeH', 'r0'], ['dr']))  # (1,1,30,1) int64
    nodes.append(helper.make_node('Sub', ['rangeW', 'c0'], ['dc']))  # (1,1,1,30)
    nodes.append(helper.make_node('Abs', ['dr'], ['adr']))
    nodes.append(helper.make_node('Abs', ['dc'], ['adc']))
    nodes.append(helper.make_node('Equal', ['adr', 'adc'], ['diag']))  # (1,1,30,30) bool 900B
    # grid size N: count rows that have any presence over all channels.
    nodes.append(helper.make_node('ReduceSum', ['input', 'ax13'], ['rpres2'], keepdims=1))  # reuse formula -> per-row presence
    inits.append(K('zf', np.array(0.0, np.float32)))
    nodes.append(helper.make_node('Greater', ['rpres', 'zf'], ['rin_b']))  # (1,1,30,1) bool : row in grid
    nodes.append(helper.make_node('Greater', ['cpres', 'zf'], ['cin_b']))  # (1,1,1,30) bool : col in grid
    nodes.append(helper.make_node('And', ['rin_b', 'cin_b'], ['valid']))  # (1,1,30,30) bool 900B
    # selection
    nodes.append(helper.make_node('And', ['diag', 'valid'], ['sel']))  # (1,1,30,30) bool 900B
    inits.append(K('u0', np.array(0, np.uint8)))
    inits.append(K('u255', np.array(255, np.uint8)))
    nodes.append(helper.make_node('Where', ['valid', 'u0', 'u255'], ['base']))  # in-grid 0 else 255
    nodes.append(helper.make_node('Where', ['sel', 'col', 'base'], ['idxg']))  # (1,1,30,30) uint8
    emit(nodes, inits, 'idxg')
    return model(nodes, inits)


# ===================================================================== 193
# 2x2 morphological opening: keep a colored cell iff it belongs to some fully-nonzero
# 2x2 block; non-kept in-grid cells -> color 0; padding -> all-False. Monochrome.
# Conv-free opening via shifted Slice+And (block) and shifted Pad+Or (cover).
# Collapse weight maps channel0->10 so idx: 0=padding, 10=in-grid background, 1-9=color.
def build_193():
    nodes, inits = [], []
    S = 20  # max grid 20; work on 20x20 region after collapse.
    wcol = np.concatenate([[10.], np.arange(1, 10)]).astype(np.float32).reshape(1, 10, 1, 1)
    inits.append(K('wcol', wcol))
    nodes.append(helper.make_node('Conv', ['input', 'wcol'], ['idxf'], kernel_shape=[1, 1]))  # 3600B f32
    nodes.append(helper.make_node('Cast', ['idxf'], ['idx30'], to=TP.UINT8))  # 900B
    inits.append(K('s0', np.array([0, 0], np.int64)))
    inits.append(K('eS', np.array([S, S], np.int64)))
    inits.append(K('aHW', np.array([2, 3], np.int64)))
    nodes.append(helper.make_node('Slice', ['idx30', 's0', 'eS', 'aHW'], ['idx']))  # (1,1,20,20) uint8 400B
    # nz = colored cell = (0 < idx < 10)
    inits.append(K('u0', np.array(0, np.uint8)))
    inits.append(K('u10', np.array(10, np.uint8)))
    nodes.append(helper.make_node('Greater', ['idx', 'u0'], ['gt0']))   # bool 400B
    nodes.append(helper.make_node('Less', ['idx', 'u10'], ['lt10']))    # bool
    nodes.append(helper.make_node('And', ['gt0', 'lt10'], ['nz']))      # (1,1,20,20) bool colored mask
    # 2x2 morphological opening via Conv erosion + ConvTranspose dilation (compact).
    nodes.append(helper.make_node('Cast', ['nz'], ['nzf'], to=TP.FLOAT16))  # (1,1,20,20) f16 800B
    inits.append(K('ones2', np.ones((1, 1, 2, 2), np.float16)))
    nodes.append(helper.make_node('Conv', ['nzf', 'ones2'], ['ero'], kernel_shape=[2, 2]))  # (1,1,19,19) f16 count
    inits.append(K('thr', np.array(3.5, np.float16)))
    nodes.append(helper.make_node('Greater', ['ero', 'thr'], ['full']))  # (1,1,19,19) bool: full block
    nodes.append(helper.make_node('Cast', ['full'], ['fullf'], to=TP.FLOAT16))  # f16 722B
    nodes.append(helper.make_node('ConvTranspose', ['fullf', 'ones2'], ['dil'], kernel_shape=[2, 2]))  # (1,1,20,20) f16
    inits.append(K('half', np.array(0.5, np.float16)))
    nodes.append(helper.make_node('Greater', ['dil', 'half'], ['kept']))  # (1,1,20,20) bool
    inits.append(K('pf', np.array(False)))
    # assemble idx: padding(idx==0)->255; in-grid non-kept->0; kept->idx(color).
    nodes.append(helper.make_node('Equal', ['idx', 'u0'], ['pad_b']))  # padding mask
    inits.append(K('u255', np.array(255, np.uint8)))
    nodes.append(helper.make_node('Where', ['pad_b', 'u255', 'u0'], ['base']))  # padding->255 else 0
    nodes.append(helper.make_node('Where', ['kept', 'idx', 'base'], ['idxsel']))  # (1,1,20,20) uint8
    # pad idx to 30x30 with 255 (out-of-range -> all-False), then one-hot at free output.
    inits.append(K('padsO', np.array([0, 0, 0, 0, 0, 0, 10, 10], np.int64)))
    nodes.append(helper.make_node('Pad', ['idxsel', 'padsO', 'u255'], ['idxpad']))  # (1,1,30,30) uint8 900B
    inits.append(K('rng10', np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)))
    nodes.append(helper.make_node('Equal', ['idxpad', 'rng10'], ['output']))
    return model(nodes, inits)
