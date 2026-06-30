#!/usr/bin/env python3
"""Task 161 minimal rebuild: full-line drawer from aligned border-pair markers.

Rule (verified 266/266 numpy on train+test+arc-gen):
  A marker color C marks lines on the grid borders. For each grid row r where
  the left edge (col 0) and the right edge (col W-1) both equal C, the whole
  row r is filled with C. For each grid col c where the top edge (row 0) and
  bottom edge (row H-1) both equal C, the whole column c is filled with C.
  The winning color C is the one with the MOST such aligned border pairs
  (ties -> lowest color index, matching ArgMax). Grid sizes (H,W) vary, so the
  last present row/col is found from the presence mask, not hard-coded.

Graph (opset 12):
  pres   = ReduceSum(input, axes=[1])                 (1,30,30) f32  present mask
  colp   = Slice pres[:,0,:]                           (1,30)
  rowp   = Slice pres[:,:,0]                           (1,30)
  lastcol= colp * (1 - shift_left(colp))               (1,30)  last present col
  lastrow= rowp * (1 - shift_left(rowp))               (1,30)
  left   = input[:,:,:,0]                              (1,10,30) per color,row
  right  = ReduceSum(input * lastcol, axes=[3])        (1,10,30)
  top    = input[:,:,0,:]                              (1,10,30) per color,col
  bot    = ReduceSum(input * lastrow, axes=[2])        (1,10,30)
  rowmask= left*right ; colmask = top*bot              (1,10,30)
  cnt    = sum(rowmask,3)+sum(colmask,3) ; cnt[0]:=-1  (1,10) per-color pair count
  Cwin   = ArgMax(cnt)                                 (1,)
  rowsel = Gather(rowmask, Cwin) ; colsel = Gather(colmask, Cwin)
  line   = max(rowsel(30,1), colsel(1,30))            (30,30)
  M      = Cast(line * pres * Cwin -> uint8)           (30,30) winning-color label
  output = Equal(M, range(10)(10,1,1)) -> bool         (1,10,30,30) FREE output
Background cells -> M=0 -> channel0 fires -> color 0 after argmax. Intermediates
kept fp32 only at (1,30,30)=900 and (30,30)=900; rest are tiny.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task161.onnx"
TASK = 161


def build():
    nodes = []
    # row0 and col0 slabs (used for both edges and presence; grid is rectangular)
    nodes.append(helper.make_node("Slice", ["input", "i0", "i1", "i3"], ["left4"]))  # (1,10,30,1) col0
    nodes.append(helper.make_node("Slice", ["input", "i0", "i1", "i2"], ["top4"]))   # (1,10,1,30) row0
    # colp[c] = any channel present in row0 col c ; rowp[r] = any in col0 row r
    nodes.append(helper.make_node("ReduceSum", ["top4"], ["colp"], axes=[0, 1, 2], keepdims=0))   # (30,)
    nodes.append(helper.make_node("ReduceSum", ["left4"], ["rowp"], axes=[0, 1, 3], keepdims=0))  # (30,)
    # shift_left(colp): drop first, pad zero at end  (1-D, len 30)
    nodes.append(helper.make_node("Slice", ["colp", "i1", "i30", "i0"], ["colp_s0"]))  # (29,)
    nodes.append(helper.make_node("Pad", ["colp_s0", "pad01"], ["colp_sh"]))  # (30,)
    nodes.append(helper.make_node("Sub", ["one", "colp_sh"], ["colp_inv"]))
    nodes.append(helper.make_node("Mul", ["colp", "colp_inv"], ["lastcol"]))  # (30,)
    nodes.append(helper.make_node("Slice", ["rowp", "i1", "i30", "i0"], ["rowp_s0"]))
    nodes.append(helper.make_node("Pad", ["rowp_s0", "pad01"], ["rowp_sh"]))
    nodes.append(helper.make_node("Sub", ["one", "rowp_sh"], ["rowp_inv"]))
    nodes.append(helper.make_node("Mul", ["rowp", "rowp_inv"], ["lastrow"]))  # (30,)
    nodes.append(helper.make_node("ArgMax", ["lastcol"], ["wcol"], axis=0, keepdims=1))  # (1,)
    nodes.append(helper.make_node("Gather", ["input", "wcol"], ["right4"], axis=3))  # (1,10,30,1)
    nodes.append(helper.make_node("ArgMax", ["lastrow"], ["wrow"], axis=0, keepdims=1))  # (1,)
    nodes.append(helper.make_node("Gather", ["input", "wrow"], ["bot4"], axis=2))   # (1,10,1,30)
    nodes.append(helper.make_node("Mul", ["left4", "right4"], ["rowmask4"]))  # (1,10,30,1)
    nodes.append(helper.make_node("Mul", ["top4", "bot4"], ["colmask4"]))     # (1,10,1,30)
    # per-color pair counts (1,10)
    nodes.append(helper.make_node("ReduceSum", ["rowmask4"], ["rcnt"], axes=[2, 3], keepdims=0))  # (1,10)
    nodes.append(helper.make_node("ReduceSum", ["colmask4"], ["ccnt"], axes=[2, 3], keepdims=0))  # (1,10)
    nodes.append(helper.make_node("Add", ["rcnt", "ccnt"], ["cnt0"]))
    nodes.append(helper.make_node("Add", ["cnt0", "bgkill"], ["cnt"]))  # (1,10)
    nodes.append(helper.make_node("ArgMax", ["cnt"], ["Cwin"], axis=1, keepdims=0))  # (1,)
    # gather winning row/col masks
    nodes.append(helper.make_node("Gather", ["rowmask4", "Cwin"], ["rowsel_kd"], axis=1))  # (1,1,30,1)
    nodes.append(helper.make_node("Gather", ["colmask4", "Cwin"], ["colsel_kd"], axis=1))  # (1,1,1,30)
    # line mask (1,1,30,30) bool = winning rowsel(1,1,30,1) OR colsel(1,1,1,30)
    nodes.append(helper.make_node("Cast", ["rowsel_kd"], ["rowsel_b"], to=TensorProto.BOOL))  # (1,1,30,1)
    nodes.append(helper.make_node("Cast", ["colsel_kd"], ["colsel_b"], to=TensorProto.BOOL))  # (1,1,1,30)
    nodes.append(helper.make_node("Or", ["rowsel_b", "colsel_b"], ["line_b"]))  # (1,1,30,30)
    # present mask (1,1,30,30) bool = rowp(1,1,30,1) AND colp(1,1,1,30) (rectangular grid)
    nodes.append(helper.make_node("Reshape", ["rowp", "sh1131"], ["rowpr"]))  # (1,1,30,1)
    nodes.append(helper.make_node("Reshape", ["colp", "sh1113"], ["colpr"]))  # (1,1,1,30)
    nodes.append(helper.make_node("Cast", ["rowpr"], ["rowp_b"], to=TensorProto.BOOL))
    nodes.append(helper.make_node("Cast", ["colpr"], ["colp_b"], to=TensorProto.BOOL))
    nodes.append(helper.make_node("And", ["rowp_b", "colp_b"], ["pres_b"]))  # (1,1,30,30)
    # winning color as uint8 scalar
    nodes.append(helper.make_node("Cast", ["Cwin"], ["Cwin_u8"], to=TensorProto.UINT8))  # (1,)
    # M (1,1,30,30) = pres ? (line ? Cwin : 0) : 255
    nodes.append(helper.make_node("Where", ["line_b", "Cwin_u8", "u0"], ["incolor"]))  # (1,1,30,30) uint8
    nodes.append(helper.make_node("Where", ["pres_b", "incolor", "u255"], ["M4"]))  # (1,1,30,30) uint8
    # output = Equal(M4(1,1,30,30), rng(1,10,1,1)) -> broadcast (1,10,30,30)
    nodes.append(helper.make_node("Equal", ["M4", "rng4"], ["output"]))  # (1,10,30,30)

    init = [
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(np.array([3], np.int64), "i3"),
        numpy_helper.from_array(np.array([30], np.int64), "i30"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array([0, 1], np.int64), "pad01"),  # (29,)->(30,) pad end
        numpy_helper.from_array(np.array([[-1e9] + [0.0] * 9], np.float32), "bgkill"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(255, np.uint8), "u255"),
        numpy_helper.from_array(np.array([1, 1, 30, 1], np.int64), "sh1131"),
        numpy_helper.from_array(np.array([1, 1, 1, 30], np.int64), "sh1113"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng4"),
    ]

    graph = helper.make_graph(
        nodes, "t161_lines",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
