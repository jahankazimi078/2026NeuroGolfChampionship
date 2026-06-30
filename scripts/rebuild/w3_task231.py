#!/usr/bin/env python3
"""Task 231 minimal rebuild: periodic-row continuation (double the width).

Rule (verified 266/266 in numpy): inputs are 5 x W (W in 6..10). Each row is
globally periodic with minimal period p in {1,2,3}. Output is 5 x 2W with
    out[i, j] = in[i, j mod p]   for j in [0, 2W).
Padding (rows >= 5 or cols >= 2W) is all-background (no channel > 0).

Detection (no in-grid column is ever all-zero, verified):
  present[j] = column j has a nonzero color  -> W = sum(present), 2W = 2*sum.
  period p valid iff sum over in-grid column-pairs of |g[:,j]-g[:,j-p]| == 0.
  p = 1 if e1==0 else 2 if e2==0 else 3.

Graph (opset 12).  Work on a (1,1,5,10) float color-index plane g (max W=10).
  g       = Conv1x1(input, [0..9])                  (1,1,5,10) f32   color idx
  pres    = ReduceMax(g>0 over rows)  -> via Clip    (1,1,1,10)       present mask
  ... period errs e1,e2 via shifted Slice/Sub/Abs/Mul/ReduceSum (scalars)
  p_idx   = 0/1/2  (= p-1) via two Less/Where on e1,e2
  idx     = Gather(MODS[3,30], p_idx)               (30,) int64      j mod p
  og      = Gather(g, idx, axis=3)                  (1,1,5,30) f32   gathered cols
  W2      = 2 * sum(present)                          scalar
  colok   = Less(arange30, W2)                       (30,) bool
  M       = Where(colok, Cast(og,int32), 250)       (1,1,5,30) int32
  Mp      = Pad(M, rows->30, value=250)             (1,1,30,30) int32
  output  = Equal(Mp, RNG[1,10,1,1])                (1,10,30,30) bool  (FREE)
Channel c fires iff Mp == c (color c); sentinel 250 matches nothing.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task231.onnx"
TASK = 231


def build():
    # colormap weight (1x1 conv): channels 1..9 -> color index (ch0 omitted)
    w_cmap = np.arange(1, 10, dtype=np.float32).reshape(1, 9, 1, 1)
    # MODS[p-1, j] = j % p for p in {1,2,3}
    mods = np.stack([np.arange(30) % p for p in (1, 2, 3)]).astype(np.int64)

    init = [
        numpy_helper.from_array(w_cmap, "w_cmap"),
        # slice helpers for cropping input to (1,9,5,10): channels 1..9, 5 rows, 10 cols
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "starts100"),
        numpy_helper.from_array(np.array([10, 5, 10], np.int64), "ends10_5_10"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes123"),
        # period-shift slice bounds (along axis 3, the width axis of g10)
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([2], np.int64), "s2"),
        numpy_helper.from_array(np.array([0], np.int64), "s0"),
        numpy_helper.from_array(np.array([10], np.int64), "e10"),
        numpy_helper.from_array(np.array([9], np.int64), "e9"),
        numpy_helper.from_array(np.array([8], np.int64), "e8"),
        # constants
        numpy_helper.from_array(np.array(0.0, np.float16), "zero_h"),
        numpy_helper.from_array(np.array(2.0, np.float16), "two_h"),
        numpy_helper.from_array(mods, "MODS"),
        numpy_helper.from_array(np.arange(30, dtype=np.float16), "arange30"),
        numpy_helper.from_array(np.array(250, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 25, 0], np.int64), "pad_rows"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "RNG"),
    ]

    nodes = [
        # crop input one-hot to (1,9,5,10), then 1x1 conv -> color-index plane
        helper.make_node("Slice",
                         ["input", "starts100", "ends10_5_10", "axes123"],
                         ["xin"]),
        helper.make_node("Conv", ["xin", "w_cmap"], ["g32"]),
        # fp16 color plane for all detection math (color idx 0..9 exact in fp16)
        helper.make_node("Cast", ["g32"], ["g"], to=TensorProto.FLOAT16),
        # uint8 color plane for the gather/assemble path
        helper.make_node("Cast", ["g32"], ["gi"], to=TensorProto.UINT8),
        # present mask over rows: present[j] = (max_i g[i,j] > 0) -> fp16 0/1
        helper.make_node("ReduceMax", ["g"], ["colmax"], axes=[2], keepdims=1),
        helper.make_node("Greater", ["colmax", "zero_h"], ["presb"]),
        helper.make_node("Cast", ["presb"], ["presf"], to=TensorProto.FLOAT16),
        # W2 = 2 * sum(present)
        helper.make_node("ReduceSum", ["presf"], ["wsum"], keepdims=0),
        helper.make_node("Mul", ["wsum", "two_h"], ["W2"]),

        # ---- period error e_p = sum( |g[:,p:10]-g[:,0:10-p]| * present[p:10] ) ----
        # in-grid columns are contiguous [0,W); present[j] (the higher index)
        # already implies the lower index j-p is in-grid, so one mask suffices.
        # e1 (shift by 1):
        helper.make_node("Slice", ["g", "s1", "e10", "ax3"], ["a1"]),
        helper.make_node("Slice", ["g", "s0", "e9", "ax3"], ["b1"]),
        helper.make_node("Sub", ["a1", "b1"], ["d1"]),
        helper.make_node("Abs", ["d1"], ["ad1"]),
        helper.make_node("Slice", ["presf", "s1", "e10", "ax3"], ["pa1"]),
        helper.make_node("Mul", ["ad1", "pa1"], ["em1"]),
        helper.make_node("ReduceSum", ["em1"], ["e1"], keepdims=0),
        # e2 (shift by 2):
        helper.make_node("Slice", ["g", "s2", "e10", "ax3"], ["a2"]),
        helper.make_node("Slice", ["g", "s0", "e8", "ax3"], ["b2"]),
        helper.make_node("Sub", ["a2", "b2"], ["d2"]),
        helper.make_node("Abs", ["d2"], ["ad2"]),
        helper.make_node("Slice", ["presf", "s2", "e10", "ax3"], ["pa2"]),
        helper.make_node("Mul", ["ad2", "pa2"], ["em2"]),
        helper.make_node("ReduceSum", ["em2"], ["e2"], keepdims=0),

        # ---- choose p_idx in {0,1,2} (= p-1) ----
        # is1 = e1==0 ; is2 = e2==0
        helper.make_node("Equal", ["e1", "zero_h"], ["is1"]),
        helper.make_node("Equal", ["e2", "zero_h"], ["is2"]),
        # p_idx = is1 ? 0 : (is2 ? 1 : 2)  (int64 scalar)
        helper.make_node("Where", ["is2", "pidx1", "pidx2"], ["pi_b"]),
        helper.make_node("Where", ["is1", "pidx0", "pi_b"], ["p_idx"]),

        # ---- index vector j mod p, gather columns ----
        helper.make_node("Gather", ["MODS", "p_idx"], ["idx"], axis=0),
        helper.make_node("Gather", ["gi", "idx"], ["og"], axis=3),

        # ---- column validity mask (j < 2W) ----
        helper.make_node("Less", ["arange30", "W2"], ["colok"]),

        # ---- assemble M (uint8), pad rows to 30, then one-hot decode (free out) ----
        helper.make_node("Where", ["colok", "og", "sent"], ["M"]),
        helper.make_node("Pad", ["M", "pad_rows", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "RNG"], ["output"]),
    ]

    # scalar int64 constants for p selection
    init += [
        numpy_helper.from_array(np.array(0, np.int64), "pidx0"),
        numpy_helper.from_array(np.array(1, np.int64), "pidx1"),
        numpy_helper.from_array(np.array(2, np.int64), "pidx2"),
    ]

    graph = helper.make_graph(
        nodes, "t231_periodic_double",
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


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
