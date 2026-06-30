#!/usr/bin/env python3
"""Builder for task 209 (blueprint stamp / lattice completion), opset-10, minimized memory.

Strategy: the reference opset-17 model already implements the correct, generalizing
algorithm (detect 4-corner crop, infer block size B, parse the key, match marker colors
to anchor blocks, stamp the scaled shape, recrop). We reproduce that *exact* algorithm
node-for-node but:
  * carry every numeric intermediate in float16 (2B) instead of int32 (4B). All values
    stay integer-valued and < 2048 (sentinel reduced from 9999 -> 1000), so float16 is
    EXACT for every quantity (coords 0..29, flat indices 0..899, row*30 <= 870, etc.).
  * replace each int32 `Equal` with the exact squared-difference mask trick
    ((a-b)^2 < 0.5) which is exact for integers in float16.
  * use int32 only transiently where ONNX genuinely requires it: Gather indices
    (small / one 30x30 transient) and floor-division (Cast f16->int32, Div, Cast back;
    all dividends are made non-negative first so truncation == floor).
  * emit the final one-hot with the relu(1-(k-m)^2) trick instead of Equal+Cast,
    which also yields color m=-1 (padding) -> all zeros for free.
  * use opset-10 spellings: GreaterOrEqual/LessOrEqual -> Greater/Less (with swapped
    args / De Morgan), Pad/ReduceSum/ReduceMin/ReduceMax with attribute axes/pads,
    Slice with input starts/ends/axes.

This does NOT memorize examples: it is the same data-dependent transformation, only the
storage dtype of intermediates changed.
"""
import os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

F16 = TensorProto.FLOAT16
I32 = TensorProto.INT32
I64 = TensorProto.INT64
B = TensorProto.BOOL

nodes = []
inits = []


def cf16(name, val, shape=None):
    a = np.array(val, np.float16)
    if shape is not None:
        a = a.reshape(shape)
    inits.append(numpy_helper.from_array(a, name))
    return name


def ci64(name, val):
    inits.append(numpy_helper.from_array(np.array(val, np.int64), name))
    return name


def N(op, ins, outs, **attrs):
    nodes.append(helper.make_node(op, ins, outs if isinstance(outs, list) else [outs], **attrs))
    return outs


# ---- scalar / grid constants (all float16) ----
cf16('BIG', 1000.0)          # sentinel, > any valid coord/index, < 2048
cf16('NEG1', -1.0)
cf16('ZERO', 0.0)
cf16('ONE', 1.0)
cf16('TWO', 2.0)
cf16('THREE', 3.0)
cf16('FOUR', 4.0)
cf16('T29', 29.0)
cf16('S30', 30.0)
cf16('HALF', 0.5)
cf16('ROW', np.arange(30), (1, 1, 30, 1))
cf16('COL', np.arange(30), (1, 1, 1, 30))
cf16('DR_GRID', np.arange(3), (1, 1, 3, 1))
cf16('DC_GRID', np.arange(5), (1, 1, 1, 5))
cf16('KERN_SCORE', np.arange(15).reshape(3, 5), (1, 1, 3, 5))
inits.append(numpy_helper.from_array(np.arange(10).reshape(1, 10, 1, 1).astype(np.int32), 'K_OH_I'))


def ci32(name, val):
    inits.append(numpy_helper.from_array(np.array(val, np.int32), name))
    return name


ci32('ZERO_I', 0)
ci32('FOUR_I', 4)

# slice / reshape / pad params (int64; these are params not intermediates)
ci64('st0', [0, 0, 0, 0])
ci64('en_29_30', [1, 1, 29, 30])
ci64('en_30_29', [1, 1, 30, 29])
ci64('ax_all', [0, 1, 2, 3])
ci64('shape900', [900])
ci64('shape15', [15])
ci64('shape1111', [1, 1, 1, 1])


def eqmask(a, b, out):
    """bool mask where float16 a==b (exact for integers): (a-b)^2 < 0.5."""
    d = N('Sub', [a, b], out + '_d')
    d2 = N('Mul', [d, d], out + '_d2')
    return N('Less', [d2, 'HALF'], out)


def ge(a, b, out):
    """a >= b  ==  not(a < b)  == b <= a == not(b>a) -> use Less(a,b) then Not, but
    cleaner: a>=b  <=> Greater(a, b-1) for integers? avoid; use Not(Less(a,b))."""
    lt = N('Less', [a, b], out + '_lt')
    return N('Not', [lt], out)


def le(a, b, out):
    """a <= b == not(a>b)."""
    gt = N('Greater', [a, b], out + '_gt')
    return N('Not', [gt], out)


def floordiv(a, b, out):
    """floor division for non-negative a (truncation == floor): cast f16->i32, Div, cast back."""
    ai = N('Cast', [a], out + '_ai', to=I32)
    bi = N('Cast', [b], out + '_bi', to=I32)
    qi = N('Div', [ai, bi], out + '_qi')
    return N('Cast', [qi], out, to=F16)


# ============ HEAD: argmax label ============
# ArgMax over the 10 one-hot channels -> color grid. Keep an int32 copy for the
# many exact integer Equal comparisons against label (cheaper than float16 eqmask:
# int32 Equal emits a bool directly, no squared-difference intermediates), and a
# float16 copy for MaxPool / Neg / Conv / Gather-data paths.
li64 = N('ArgMax', ['input'], 'label_i64', axis=1, keepdims=1)
label_i = N('Cast', [li64], 'label_i', to=I32)      # colors 0..9, int32
label = N('Cast', [li64], 'label', to=F16)          # colors 0..9, float16

mask4 = N('Equal', [label_i, 'FOUR_I'], 'mask4')     # bool
mask0 = N('Equal', [label_i, 'ZERO_I'], 'mask0')     # bool

mask4h = N('Cast', [mask4], 'mask4h', to=F16)
row_has4h = N('ReduceMax', [mask4h], 'row_has4h', axes=[3], keepdims=1)
row_has4 = N('Cast', [row_has4h], 'row_has4', to=B)
col_has4h = N('ReduceMax', [mask4h], 'col_has4h', axes=[2], keepdims=1)
col_has4 = N('Cast', [col_has4h], 'col_has4', to=B)

r4min = N('Where', [row_has4, 'ROW', 'BIG'], 'r4min')
r_top = N('ReduceMin', [r4min], 'r_top', axes=[2, 3], keepdims=1)
r4max = N('Where', [row_has4, 'ROW', 'NEG1'], 'r4max')
r_bot = N('ReduceMax', [r4max], 'r_bot', axes=[2, 3], keepdims=1)
c4min = N('Where', [col_has4, 'COL', 'BIG'], 'c4min')
c_left = N('ReduceMin', [c4min], 'c_left', axes=[2, 3], keepdims=1)
c4max = N('Where', [col_has4, 'COL', 'NEG1'], 'c4max')
c_right = N('ReduceMax', [c4max], 'c_right', axes=[2, 3], keepdims=1)

OHm1 = N('Sub', [r_bot, r_top], 'OHm1')
OWm1 = N('Sub', [c_right, c_left], 'OWm1')

r_ge_top = ge('ROW', r_top, 'r_ge_top')
r_le_bot = le('ROW', r_bot, 'r_le_bot')
row_in = N('And', [r_ge_top, r_le_bot], 'row_in')
c_ge_left = ge('COL', c_left, 'c_ge_left')
c_le_right = le('COL', c_right, 'c_le_right')
col_in = N('And', [c_ge_left, c_le_right], 'col_in')
inside = N('And', [row_in, col_in], 'inside')
outside = N('Not', [inside], 'outside')

# neighbor-equality (template detection): compare label to up / left shifted.
# opset-10 Pad supports only float, so the shift + equality run in float16 (eqmask).
neg_label = N('Neg', [label], 'neg_label')
ltop = N('Slice', [label, 'st0', 'en_29_30', 'ax_all'], 'ltop')
label_up = N('Pad', [ltop], 'label_up', mode='constant', pads=[0, 0, 1, 0, 0, 0, 0, 0], value=-1.0)
lleft = N('Slice', [label, 'st0', 'en_30_29', 'ax_all'], 'lleft')
label_left = N('Pad', [lleft], 'label_left', mode='constant', pads=[0, 0, 0, 1, 0, 0, 0, 0], value=-1.0)
eq_up = eqmask(label, label_up, 'eq_up')
eq_left = eqmask(label, label_left, 'eq_left')
eq_any = N('Or', [eq_up, eq_left], 'eq_any')
neq_both = N('Not', [eq_any], 'neq_both')

# uniform-block tests via MaxPool (max == -min  -> uniform within window)
# window-uniform = (max == min). Since max-(-min) = max+neg_min >= 0 for integers,
# uniform iff (max + neg_min) < 0.5 -- one Add + one Less, no squared intermediate.
max_s3 = N('MaxPool', [label], 'max_s3', kernel_shape=[3, 3], pads=[0, 0, 2, 2], strides=[1, 1])
neg_min_s3 = N('MaxPool', [neg_label], 'neg_min_s3', kernel_shape=[3, 3], pads=[0, 0, 2, 2], strides=[1, 1])
span_s3 = N('Add', [max_s3, neg_min_s3], 'span_s3')
uniform_s3 = N('Less', [span_s3, 'HALF'], 'uniform_s3')
max_s4 = N('MaxPool', [label], 'max_s4', kernel_shape=[4, 4], pads=[0, 0, 3, 3], strides=[1, 1])
neg_min_s4 = N('MaxPool', [neg_label], 'neg_min_s4', kernel_shape=[4, 4], pads=[0, 0, 3, 3], strides=[1, 1])
span_s4 = N('Add', [max_s4, neg_min_s4], 'span_s4')
uniform_s4 = N('Less', [span_s4, 'HALF'], 'uniform_s4')

# flatten label for Gather (data may be float16)
label_flat = N('Reshape', [label, 'shape900'], 'label_flat')   # float16 [900]

OH_a = N('Add', [OHm1, 'ONE'], 'OH_a')
OW_a = N('Add', [OWm1, 'ONE'], 'OW_a')
row_in_out = le('ROW', OHm1, 'row_in_out')
col_in_out = le('COL', OWm1, 'col_in_out')
out_bbox = N('And', [row_in_out, col_in_out], 'out_bbox')

row_eq0 = eqmask('ROW', 'ZERO', 'row_eq0')
col_eq0 = eqmask('COL', 'ZERO', 'col_eq0')
row_eqhm1 = eqmask('ROW', OHm1, 'row_eqhm1')
col_eqwm1 = eqmask('COL', OWm1, 'col_eqwm1')
row_edge = N('Or', [row_eq0, row_eqhm1], 'row_edge')
col_edge = N('Or', [col_eq0, col_eqwm1], 'col_edge')
is_corner = N('And', [row_edge, col_edge], 'is_corner')

mask0or4 = N('Or', [mask0, mask4], 'mask0or4')
non4nz = N('Not', [mask0or4], 'non4nz')
tmpl = N('And', [inside, non4nz], 'tmpl')
key = N('And', [outside, non4nz], 'key')

keyh = N('Cast', [key], 'keyh', to=F16)
row_haskeyh = N('ReduceMax', [keyh], 'row_haskeyh', axes=[3], keepdims=1)
row_haskey = N('Cast', [row_haskeyh], 'row_haskey', to=B)
col_haskeyh = N('ReduceMax', [keyh], 'col_haskeyh', axes=[2], keepdims=1)
col_haskey = N('Cast', [col_haskeyh], 'col_haskey', to=B)
krmin = N('Where', [row_haskey, 'ROW', 'BIG'], 'krmin')
kr_top = N('ReduceMin', [krmin], 'kr_top', axes=[2, 3], keepdims=1)
krmax = N('Where', [row_haskey, 'ROW', 'NEG1'], 'krmax')
kr_bot = N('ReduceMax', [krmax], 'kr_bot', axes=[2, 3], keepdims=1)
kcmin = N('Where', [col_haskey, 'COL', 'BIG'], 'kcmin')
kc_left = N('ReduceMin', [kcmin], 'kc_left', axes=[2, 3], keepdims=1)
kcmax = N('Where', [col_haskey, 'COL', 'NEG1'], 'kcmax')
kc_right = N('ReduceMax', [kcmax], 'kc_right', axes=[2, 3], keepdims=1)

# block size S detection
strict_TL = N('And', [tmpl, neq_both], 'strict_TL')
strict_TLh = N('Cast', [strict_TL], 'strict_TLh', to=F16)
n_strict = N('ReduceSum', [strict_TLh], 'n_strict', axes=[2, 3], keepdims=1)
valid_s3 = N('And', [strict_TL, uniform_s3], 'valid_s3')
valid_s3h = N('Cast', [valid_s3], 'valid_s3h', to=F16)
n_valid_s3 = N('ReduceSum', [valid_s3h], 'n_valid_s3', axes=[2, 3], keepdims=1)
s_ok_s3 = eqmask(n_valid_s3, n_strict, 's_ok_s3')
valid_s4 = N('And', [strict_TL, uniform_s4], 'valid_s4')
valid_s4h = N('Cast', [valid_s4], 'valid_s4h', to=F16)
n_valid_s4 = N('ReduceSum', [valid_s4h], 'n_valid_s4', axes=[2, 3], keepdims=1)
s_ok_s4 = eqmask(n_valid_s4, n_strict, 's_ok_s4')
s_pre = N('Where', [s_ok_s3, 'THREE', 'TWO'], 's_pre')
S = N('Where', [s_ok_s4, 'FOUR', s_pre], 'S')

# template anchor (top-left of template region)
tmplh = N('Cast', [tmpl], 'tmplh', to=F16)
row_hastmplh = N('ReduceMax', [tmplh], 'row_hastmplh', axes=[3], keepdims=1)
row_hastmpl = N('Cast', [row_hastmplh], 'row_hastmpl', to=B)
col_hastmplh = N('ReduceMax', [tmplh], 'col_hastmplh', axes=[2], keepdims=1)
col_hastmpl = N('Cast', [col_hastmplh], 'col_hastmpl', to=B)
trmin = N('Where', [row_hastmpl, 'ROW', 'BIG'], 'trmin')
tr_anchor = N('ReduceMin', [trmin], 'tr_anchor', axes=[2, 3], keepdims=1)
tcmin = N('Where', [col_hastmpl, 'COL', 'BIG'], 'tcmin')
tc_anchor = N('ReduceMin', [tcmin], 'tc_anchor', axes=[2, 3], keepdims=1)

# sample kernel of template anchor block to find anchor color
s_dr = N('Mul', [S, 'DR_GRID'], 's_dr')
s_dc = N('Mul', [S, 'DC_GRID'], 's_dc')
ksr = N('Add', [tr_anchor, s_dr], 'ksr')
ksc = N('Add', [tc_anchor, s_dc], 'ksc')
ksr1 = N('Min', [ksr, 'T29'], 'ksr1')
ksr_cl = N('Max', [ksr1, 'ZERO'], 'ksr_cl')
ksc1 = N('Min', [ksc, 'T29'], 'ksc1')
ksc_cl = N('Max', [ksc1, 'ZERO'], 'ksc_cl')
ksr30 = N('Mul', [ksr_cl, 'S30'], 'ksr30')
kflat = N('Add', [ksr30, ksc_cl], 'kflat')           # float16 [1,1,3,5]
kflat_i = N('Cast', [kflat], 'kflat_i', to=I32)      # gather idx
kern_label = N('Gather', [label_flat, kflat_i], 'kern_label')   # float16 [1,1,3,5]

tmpl_flat = N('Reshape', [tmplh, 'shape900'], 'tmpl_flat')      # float16 [900]
kern_tmplh = N('Gather', [tmpl_flat, kflat_i], 'kern_tmplh')    # float16 [1,1,3,5]
kern_tmpl = N('Cast', [kern_tmplh], 'kern_tmpl', to=B)
kern_score = N('Where', [kern_tmpl, 'KERN_SCORE', 'BIG'], 'kern_score')
k_pick = N('ReduceMin', [kern_score], 'k_pick', axes=[2, 3], keepdims=0)   # f16 [1,1]
k_pick_i = N('Cast', [k_pick], 'k_pick_i', to=I32)
kern_label_flat = N('Reshape', [kern_label, 'shape15'], 'kern_label_flat')
k_anchor = N('Gather', [kern_label_flat, k_pick_i], 'k_anchor')            # f16 [1,1]

k_anchor_i = N('Cast', [k_anchor], 'k_anchor_i', to=I32)   # scalar
ind = N('Equal', [label_i, k_anchor_i], 'ind')       # bool [1,1,30,30], exact int Equal
ind_f = N('Cast', [ind], 'ind_f', to=F16)
kern_eq_anchor = eqmask(kern_label, k_anchor, 'kern_eq_anchor')   # small 3x5, eqmask fine
kernel = N('And', [kern_eq_anchor, kern_tmpl], 'kernel')
kernel_f = N('Cast', [kernel], 'kernel_f', to=F16)
total_vote = N('Conv', [ind_f, kernel_f], 'total_vote', kernel_shape=[3, 5], pads=[0, 0, 2, 4], strides=[1, 1])

# alignment search bounds
ki_rel = N('Sub', ['ROW', kr_top], 'ki_rel')
kj_rel = N('Sub', ['COL', kc_left], 'kj_rel')
khm1 = N('Sub', [kr_bot, kr_top], 'khm1')
kh = N('Add', [khm1, 'ONE'], 'kh')
kwm1 = N('Sub', [kc_right, kc_left], 'kwm1')
kw = N('Add', [kwm1, 'ONE'], 'kw')
s_kh = N('Mul', [kh, S], 's_kh')
s_kw = N('Mul', [kw, S], 's_kw')
tra_rel = N('Sub', [tr_anchor, r_top], 'tra_rel')
tca_rel = N('Sub', [tc_anchor, c_left], 'tca_rel')
ki_rel_max = floordiv(tra_rel, S, 'ki_rel_max')
kj_rel_max = floordiv(tca_rel, S, 'kj_rel_max')
tra_plus_kh = N('Add', [tra_rel, s_kh], 'tra_plus_kh')
ki_min_num = N('Sub', [tra_plus_kh, OH_a], 'ki_min_num')
ki_min_num_ps = N('Add', [ki_min_num, S], 'ki_min_num_ps')
ki_min_num_p = N('Sub', [ki_min_num_ps, 'ONE'], 'ki_min_num_p')
ki_min_num_pp = N('Max', [ki_min_num_p, 'ZERO'], 'ki_min_num_pp')
ki_rel_min = floordiv(ki_min_num_pp, S, 'ki_rel_min')
tca_plus_kw = N('Add', [tca_rel, s_kw], 'tca_plus_kw')
kj_min_num = N('Sub', [tca_plus_kw, OW_a], 'kj_min_num')
kj_min_num_ps = N('Add', [kj_min_num, S], 'kj_min_num_ps')
kj_min_num_p = N('Sub', [kj_min_num_ps, 'ONE'], 'kj_min_num_p')
kj_min_num_pp = N('Max', [kj_min_num_p, 'ZERO'], 'kj_min_num_pp')
kj_rel_min = floordiv(kj_min_num_pp, S, 'kj_rel_min')

ki_ge = ge(ki_rel, ki_rel_min, 'ki_ge')
ki_le = le(ki_rel, ki_rel_max, 'ki_le')
ki_fit = N('And', [ki_ge, ki_le], 'ki_fit')
kj_ge = ge(kj_rel, kj_rel_min, 'kj_ge')
kj_le = le(kj_rel, kj_rel_max, 'kj_le')
kj_fit = N('And', [kj_ge, kj_le], 'kj_fit')
align_fits = N('And', [ki_fit, kj_fit], 'align_fits')
vote_masked = N('Where', [align_fits, total_vote, 'NEG1'], 'vote_masked')

vote_flat = N('Reshape', [vote_masked, 'shape900'], 'vote_flat')
best_i64 = N('ArgMax', [vote_flat], 'best_i64', axis=0, keepdims=0)
best = N('Cast', [best_i64], 'best', to=F16)
ki_star = floordiv(best, 'S30', 'ki_star')
ki_x30 = N('Mul', [ki_star, 'S30'], 'ki_x30')
kj_star = N('Sub', [best, ki_x30], 'kj_star')
ki_star_4d = N('Reshape', [ki_star, 'shape1111'], 'ki_star_4d')
kj_star_4d = N('Reshape', [kj_star, 'shape1111'], 'kj_star_4d')
ki_rel_s = N('Sub', [ki_star_4d, kr_top], 'ki_rel_s')
kj_rel_s = N('Sub', [kj_star_4d, kc_left], 'kj_rel_s')
s_ki_rel_s = N('Mul', [S, ki_rel_s], 's_ki_rel_s')
s_kj_rel_s = N('Mul', [S, kj_rel_s], 's_kj_rel_s')
tr_minus = N('Sub', [tr_anchor, s_ki_rel_s], 'tr_minus')
tc_minus = N('Sub', [tc_anchor, s_kj_rel_s], 'tc_minus')
KOR = N('Sub', [tr_minus, r_top], 'KOR')
KOC = N('Sub', [tc_minus, c_left], 'KOC')

fkr_off = N('Sub', ['ROW', KOR], 'fkr_off')
fkc_off = N('Sub', ['COL', KOC], 'fkc_off')
fkr_off_p = N('Max', [fkr_off, 'ZERO'], 'fkr_off_p')
fkc_off_p = N('Max', [fkc_off, 'ZERO'], 'fkc_off_p')
fsrc_r_rel = floordiv(fkr_off_p, S, 'fsrc_r_rel')
fsrc_c_rel = floordiv(fkc_off_p, S, 'fsrc_c_rel')
fsrc_r = N('Add', [fsrc_r_rel, kr_top], 'fsrc_r')
fsrc_c = N('Add', [fsrc_c_rel, kc_left], 'fsrc_c')
fsrc_r1 = N('Min', [fsrc_r, 'T29'], 'fsrc_r1')
fsrc_r_cl = N('Max', [fsrc_r1, 'ZERO'], 'fsrc_r_cl')
fsrc_c1 = N('Min', [fsrc_c, 'T29'], 'fsrc_c1')
fsrc_c_cl = N('Max', [fsrc_c1, 'ZERO'], 'fsrc_c_cl')
fsrc_r30 = N('Mul', [fsrc_r_cl, 'S30'], 'fsrc_r30')
fsrc_flat = N('Add', [fsrc_r30, fsrc_c_cl], 'fsrc_flat')       # f16 [1,1,30,30]
fsrc_flat_i = N('Cast', [fsrc_flat], 'fsrc_flat_i', to=I32)    # one transient int32 30x30
fstamp = N('Gather', [label_flat, fsrc_flat_i], 'fstamp')      # f16 [1,1,30,30]

fkr_lt = N('Less', [fkr_off, s_kh], 'fkr_lt')
fkc_lt = N('Less', [fkc_off, s_kw], 'fkc_lt')
fkr_ge0 = ge(fkr_off, 'ZERO', 'fkr_ge0')
fkc_ge0 = ge(fkc_off, 'ZERO', 'fkc_ge0')
fkr_v = N('And', [fkr_ge0, fkr_lt], 'fkr_v')
fkc_v = N('And', [fkc_ge0, fkc_lt], 'fkc_v')
fkey_v = N('And', [fkr_v, fkc_v], 'fkey_v')
key_stamp = N('Where', [fkey_v, fstamp, 'ZERO'], 'key_stamp')          # f16
corner_or_stamp = N('Where', [is_corner, 'FOUR', key_stamp], 'corner_or_stamp')
out_label = N('Where', [out_bbox, corner_or_stamp, 'NEG1'], 'out_label')   # f16, -1 outside

# one-hot via Equal(out_label, K_OH): bool [1,10,30,30] (9000B) -> Cast to float32.
# m=-1 (padding) matches no channel 0..9 -> all-zero, correct.
out_label_i = N('Cast', [out_label], 'out_label_i', to=I32)
onehot_b = N('Equal', [out_label_i, 'K_OH_I'], 'onehot_b')
N('Cast', [onehot_b], 'output', to=TensorProto.FLOAT)

graph = helper.make_graph(
    nodes, 'task209',
    [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])],
    inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 10)])
model.ir_version = 7
onnx.checker.check_model(model, full_check=True)

outdir = 'data/processed/wf_b'
os.makedirs(outdir, exist_ok=True)
path = os.path.join(outdir, 'task209.onnx')
onnx.save(model, path)
print('wrote', path, 'nodes', len(nodes), 'inits', len(inits))
