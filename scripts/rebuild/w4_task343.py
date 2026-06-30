#!/usr/bin/env python3
"""Task 343 minimal rebuild: horizontal periodic tiling completion.

Rule (verified 266/266 in numpy): every grid is 5x15. The input shows a
column-periodic pattern truncated partway across; the output is that pattern
extended to fill all 15 columns. The period P is the smallest shift such that
every nonempty input column c equals column c-P (empty/truncated columns are
ignored). Output[:,c] = input[:, c mod P].

Graph (opset 12), period detection then a width-axis Gather:
  color    = ArgMax(input, axis=1)                  (1,1,30,30) int64
  gcolor   = Slice rows0:5 cols0:15 -> reshape      (5,15)      int64
  nonempty = ReduceMax(gcolor>0 over rows)          (1,15)      int  col has color
  shifted  = Gather(gcolor, IDX, axis=1)            (5,15,15)   gcolor[r,c-P]
  diff     = (gcolor[:,None,:] != shifted)          (5,15,15)   bool->int
  diffany  = ReduceMax(diff over rows)              (15,15)     P,c differ
  mism     = MASKPC * nonempty * diffany            (15,15)     valid-shift mismatches
  badP     = ReduceSum(mism over c)                 (15,)       per-P mismatch count
  valid    = (badP == 0)                            (15,)       1 where P works
  Pidx     = ArgMax(valid)                          ()          smallest valid P-1
  src      = Gather(TBL, Pidx, axis=0)              (30,)       c mod P (c>=15 -> 29 empty)
  output   = Gather(input, src, axis=3)             (1,10,30,30) periodic tiling
TBL/IDX/MASKPC are tiny constant index tables.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task343.onnx"
TASK = 343


def build():
    # constant tables
    TBL = np.zeros((15, 15), dtype=np.int32)      # TBL[P-1,c] = c % P  (grid cols 0..14)
    for P in range(1, 16):
        for c in range(15):
            TBL[P - 1, c] = c % P
    IDX = np.zeros((15, 15), dtype=np.int32)      # IDX[P-1,c] = max(c-P,0)
    MASKPC = np.zeros((15, 15), dtype=bool)       # True iff c>=P (shift valid)
    for P in range(1, 16):
        for c in range(15):
            IDX[P - 1, c] = max(c - P, 0)
            MASKPC[P - 1, c] = c >= P
    TBL = TBL.astype(np.int32)
    # Conv weight over full 30x30 one-hot input (kernel covers all 30 rows, width 1)
    Wcode = np.zeros((1, 10, 30, 1), dtype=np.float32)   # column base-10 code
    for ch in range(10):
        for r in range(5):
            Wcode[0, ch, r, 0] = ch * (10 ** r)

    init = [
        numpy_helper.from_array(Wcode, "Wcode"),
        numpy_helper.from_array(np.array([0], np.int64), "sl0"),
        numpy_helper.from_array(np.array([15], np.int64), "sl15"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(IDX, "IDX"),
        numpy_helper.from_array(MASKPC, "MASKPC"),
        numpy_helper.from_array(TBL, "TBL"),
        numpy_helper.from_array(np.array([0, 15], np.int64), "padspec"),
        numpy_helper.from_array(np.array(29, np.int32), "pad29"),
        numpy_helper.from_array(np.array(0, np.int32), "zerov32"),
        numpy_helper.from_array(np.array(0, np.uint8), "zerou8"),
        numpy_helper.from_array(np.array([15], np.int64), "shp15"),
        numpy_helper.from_array(np.array([1, 15], np.int64), "shp1_15"),
    ]

    nodes = [
        # per-column base-10 code via Conv on full input (column empty <=> code == 0)
        helper.make_node("Conv", ["input", "Wcode"], ["codec"]),  # (1,1,1,30) f32
        helper.make_node("Slice", ["codec", "sl0", "sl15", "ax3"], ["code15"]),  # (1,1,1,15)
        helper.make_node("Reshape", ["code15", "shp1_15"], ["codef"]),  # (1,15) f32
        helper.make_node("Cast", ["codef"], ["codeRow"], to=TensorProto.INT32),  # (1,15) i32
        helper.make_node("Reshape", ["codeRow", "shp15"], ["code1"]),   # (15,) i32
        # nonempty column mask: code > 0
        helper.make_node("Greater", ["codeRow", "zerov32"], ["nonempty"]),  # (1,15) bool
        # shifted column code code[c-P]
        helper.make_node("Gather", ["code1", "IDX"], ["shifted"], axis=0),  # (15,15) i32
        helper.make_node("Equal", ["codeRow", "shifted"], ["eq"]),          # (15,15) bool
        helper.make_node("Not", ["eq"], ["neq"]),                           # column differs
        # mismatch = differs AND (c>=P) AND nonempty[c]   (all bool)
        helper.make_node("And", ["neq", "MASKPC"], ["a1"]),       # (15,15) bool
        helper.make_node("And", ["a1", "nonempty"], ["mismb"]),   # (15,15) bool broadcast
        helper.make_node("Cast", ["mismb"], ["mismi"], to=TensorProto.UINT8),  # (15,15) u8
        helper.make_node("ReduceMax", ["mismi"], ["badP"],
                         axes=[1], keepdims=0),                    # (15,) u8
        helper.make_node("Equal", ["badP", "zerou8"], ["validb"]),  # (15,) bool
        helper.make_node("Cast", ["validb"], ["validi"], to=TensorProto.INT32),
        helper.make_node("ArgMax", ["validi"], ["Pidx"], axis=0, keepdims=0),  # ()
        helper.make_node("Gather", ["TBL", "Pidx"], ["src15"], axis=0),  # (15,) i64
        # pad output cols 15..29 to source col 29 (always empty -> all-zero output cols)
        helper.make_node("Pad", ["src15", "padspec", "pad29"], ["src"]),  # (30,)
        helper.make_node("Gather", ["input", "src"], ["output"], axis=3),
    ]

    graph = helper.make_graph(
        nodes, "t343_periodic_tile",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
