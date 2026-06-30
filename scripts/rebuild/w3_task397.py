#!/usr/bin/env python3
"""Task 397 minimal rebuild: 2x2 objects drop a 2-wide trail of 3s (family=count).

Rule (verified 266/266 in numpy + ORT): every grid is 10x10.  Each isolated 2x2
fully-nonzero object emits a 2-wide trail of color 3 directly below it (same two
columns), of length = number of DISTINCT colors in the 2x2 block (1..4), clipped
at the grid bottom edge.  Objects never share a 2x2 window (no overlap), so each
TL anchor (r,c) of an all-nonzero 2x2 block is one object.

Tensor pipeline (all on a 10x10 crop, fp16 grids, bool masks):
  g            = value grid (1x1 Conv [0..9])                       (1,1,10,10)
  corners      = Conv 2x2 corner-pickers (pads bottom/right)        (1,4,10,10)
                 ch0=a=g(r,c) ch1=b=g(r,c+1) ch2=c=g(r+1,c) ch3=d=g(r+1,c+1)
  M            = (a>0)&(b>0)&(c>0)&(d>0)  -> 2x2-all-nonzero anchor   bool
  D            = 1 + [b!=a] + [c!=a]&[c!=b] + [d!=a]&[d!=b]&[d!=c]   distinct count
  S            = M * D                                              anchor count grid
  Sc(r,j)      = max(S(r,j), S(r,j-1))  (column expand to both object cols)
  TH(k)        = GreaterOrEqual(Sc, k+1), k=0..3  via broadcast vs (1,4,1,1)
  trail        = OR_k shift_down(TH_k, 2+k)  via one Conv (1,4,6,1) kernel
                 cell (i,j) lit iff some anchor row r=i-2-k has Sc(r,j) >= k+1
  Mv           = where(trail, 3, g)                                 (1,1,10,10)
  Mvp          = Pad(Mv, -1) to (1,1,30,30)   (-1 sentinel outside grid)
  output       = Equal(Mvp, [0..9] (1,10,1,1))  -> (1,10,30,30) bool  (FREE)

Channel 0 fires on in-grid background (value 0); pad region = -1 matches nothing
so all channels stay False outside the grid.  Distinct-count formula verified
equal to len(set(.)) on all 660 anchor windows across the examples.
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task397.onnx"
TASK = 397
N = 10  # grid is always 10x10


def build():
    F16 = TensorProto.FLOAT16
    # 1x1 colour-index weight [0..9] (fp32 Conv on the fp32 input -> value grid)
    w_idx = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    # corner shift pickers (fp16): one 2x2 kernel per shifted corner of the 2x2 block.
    #   a = g(r,c)   (reuse g directly, no shift)
    #   b = g(r,c+1) ; c = g(r+1,c) ; d = g(r+1,c+1)
    w_b = np.zeros((1, 1, 2, 2), np.float16); w_b[0, 0, 0, 1] = 1.0
    w_c = np.zeros((1, 1, 2, 2), np.float16); w_c[0, 0, 1, 0] = 1.0
    w_d = np.zeros((1, 1, 2, 2), np.float16); w_d[0, 0, 1, 1] = 1.0
    # trail Conv kernel (1,4,6,2): out(i,j) = sum_k [TH_k(i-(2+k),j-1)+TH_k(i-(2+k),j)]
    # the second (width) tap performs the column-expand (object occupies cols c,c+1)
    # pads top=5, left=1 keep the 10x10 frame.
    w_trail = np.zeros((1, 4, 6, 2), np.float16)
    for k in range(4):
        w_trail[0, k, 3 - k, 0] = 1.0
        w_trail[0, k, 3 - k, 1] = 1.0

    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([N, N], np.int64), "en"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax"),
        numpy_helper.from_array(w_idx, "w_idx"),
        numpy_helper.from_array(w_b, "w_b"),
        numpy_helper.from_array(w_c, "w_c"),
        numpy_helper.from_array(w_d, "w_d"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(w_trail, "w_trail"),
        numpy_helper.from_array(np.array(3, np.uint8), "three"),
        # final pad (1,1,10,10)->(1,1,30,30), sentinel 255 (matches no colour)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "padOut"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        # value grid: 1x1 Conv on full fp32 input -> (1,1,30,30); crop -> fp16
        helper.make_node("Conv", ["input", "w_idx"], ["g32"],
                         kernel_shape=[1, 1]),
        helper.make_node("Slice", ["g32", "st", "en", "ax"], ["g10"]),
        helper.make_node("Cast", ["g10"], ["g"], to=F16),
        # a=g (no shift); b,c,d are the other three corners of the 2x2 block at TL
        helper.make_node("Conv", ["g", "w_b"], ["b"],
                         kernel_shape=[2, 2], pads=[0, 0, 1, 1]),
        helper.make_node("Conv", ["g", "w_c"], ["cc"],
                         kernel_shape=[2, 2], pads=[0, 0, 1, 1]),
        helper.make_node("Conv", ["g", "w_d"], ["d"],
                         kernel_shape=[2, 2], pads=[0, 0, 1, 1]),
        # anchor mask: all four corners nonzero (> 0.5)
        helper.make_node("Greater", ["g", "half"], ["pa"]),
        helper.make_node("Greater", ["b", "half"], ["pb"]),
        helper.make_node("Greater", ["cc", "half"], ["pc"]),
        helper.make_node("Greater", ["d", "half"], ["pd"]),
        helper.make_node("And", ["pa", "pb"], ["pab"]),
        helper.make_node("And", ["pc", "pd"], ["pcd"]),
        helper.make_node("And", ["pab", "pcd"], ["M"]),
        # 6 pairwise equalities (a == g)
        helper.make_node("Equal", ["b", "g"], ["e_ba"]),
        helper.make_node("Equal", ["cc", "g"], ["e_ca"]),
        helper.make_node("Equal", ["cc", "b"], ["e_cb"]),
        helper.make_node("Equal", ["d", "g"], ["e_da"]),
        helper.make_node("Equal", ["d", "b"], ["e_db"]),
        helper.make_node("Equal", ["d", "cc"], ["e_dc"]),
        # duplicate indicators among the three "later" cells (b,c,d):
        #   e_ba: b duplicates a ; dupc: c duplicates a or b ; dupd: d duplicates a,b or c
        helper.make_node("Or", ["e_ca", "e_cb"], ["dupc"]),
        helper.make_node("Or", ["e_da", "e_db"], ["dupd0"]),
        helper.make_node("Or", ["dupd0", "e_dc"], ["dupd"]),
        # distinct = 4 - (#dup).  Level masks Lk = anchor AND (distinct >= k):
        #   distinct>=2  <=> not all three dup       = Not(e_ba & dupc & dupd)
        #   distinct>=4  <=> none dup                = Not(e_ba | dupc | dupd)
        #   distinct>=3  <=> at most one dup         = Not(ge2dup)
        helper.make_node("And", ["e_ba", "dupc"], ["a1"]),
        helper.make_node("Or", ["e_ba", "dupc"], ["o1"]),
        helper.make_node("And", ["a1", "dupd"], ["all3dup"]),
        helper.make_node("Not", ["all3dup"], ["any2"]),       # distinct>=2
        helper.make_node("Or", ["o1", "dupd"], ["anydup"]),
        helper.make_node("Not", ["anydup"], ["all4"]),        # distinct>=4
        helper.make_node("And", ["dupd", "o1"], ["x2"]),
        helper.make_node("Or", ["a1", "x2"], ["ge2dup"]),
        helper.make_node("Not", ["ge2dup"], ["any3"]),        # distinct>=3
        helper.make_node("And", ["M", "any2"], ["L2"]),
        helper.make_node("And", ["M", "any3"], ["L3"]),
        helper.make_node("And", ["M", "all4"], ["L4"]),
        # stack level masks (1,4,10,10) bool : [L1=M, L2, L3, L4]
        helper.make_node("Concat", ["M", "L2", "L3", "L4"], ["TH"], axis=1),
        helper.make_node("Cast", ["TH"], ["THf"], to=F16),
        # trail = OR_k shift_down(TH_k, 2+k) AND column-expand, via Conv (1,4,6,2)
        helper.make_node("Conv", ["THf", "w_trail"], ["traw"],
                         kernel_shape=[6, 2], pads=[5, 1, 0, 0]),
        helper.make_node("Greater", ["traw", "half"], ["trail"]),
        # value grid (uint8) with trail painted 3
        helper.make_node("Cast", ["g"], ["gu"], to=TensorProto.UINT8),
        helper.make_node("Where", ["trail", "three", "gu"], ["Mv"]),
        # Pad to 30x30 with sentinel 255, then one-hot Equal -> bool output
        helper.make_node("Pad", ["Mv", "padOut", "sent"], ["Mvp"]),
        helper.make_node("Equal", ["Mvp", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t397_trail",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task397.json"))
    bad = 0
    total = 0
    for split in ("train", "test", "arc-gen"):
        for e in task[split]:
            total += 1
            a0 = np.array(e["input"])
            H, W = a0.shape
            gp = np.zeros((H + 1, W + 1), int)
            gp[:H, :W] = a0
            a = gp[:H, :W]
            b = gp[:H, 1:W + 1]
            c = gp[1:H + 1, :W]
            d = gp[1:H + 1, 1:W + 1]
            M = (a > 0) & (b > 0) & (c > 0) & (d > 0)
            D = (1 + (b != a).astype(int)
                 + ((c != a) & (c != b)).astype(int)
                 + ((d != a) & (d != b) & (d != c)).astype(int))
            S = np.where(M, D, 0)
            Sl = np.zeros_like(S)
            Sl[:, 1:] = S[:, :W - 1]
            Sc = np.maximum(S, Sl)
            trail = np.zeros((H, W), bool)
            for k in range(4):
                sh = np.zeros((H, W), int)
                if 2 + k < H:
                    sh[2 + k:, :] = Sc[:H - (2 + k), :]
                trail |= (sh >= k + 1)
            pred = a0.copy()
            pred[trail] = 3
            if not np.array_equal(pred, np.array(e["output"])):
                bad += 1
    print(f"numpy rule: {bad} wrong of {total}")
    return bad == 0


def main():
    assert verify_numpy(), "numpy rule failed"
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"score_model: wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} points={points}")
    assert wrong == 0 and mem is not None and (mem + params) < 20233


if __name__ == "__main__":
    main()
