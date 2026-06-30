#!/usr/bin/env python3
"""Task 202 minimal rebuild: band line-expansion (single unified pipeline).

Rule (verified 230/230 harness-valid examples; 37 are >30x30 and dropped by the
harness's convert_to_numpy): the grid is partitioned into solid-color bands that
are either all horizontal (every row one color) or all vertical (every column one
color); each band holds exactly one 0. A horizontal band's 0 expands to a full
vertical line through it (its band-column); a vertical band's 0 expands to a full
horizontal line. Output = input with those band lines set to 0.

One-hot X=(1,10,30,30): ch0 = zero mask Z, ch1..9 = colors C.
  rowhas[k,r]=max_c C[k,r,c]   colhas[k,c]=max_r C[k,r,c]
  isHoriz = (max_r sum_k rowhas[k,r]) <= 1     every row holds <=1 color
  S = isHoriz?rowhas:colhas (k,n)   Zin = isHoriz?Z:Z^T   (band-major axis)
  R = S^T @ (S @ Zin)                 (n,n) >0 where band has a 0 in that line
  OutZ = isHoriz?R:R^T               (r,c)
  output ch0 = OutZ ; output ch>=1 = C with OutZ cells cleared
Final output built as Where(OutZ, onehot(color0)=(1,10,1,1), input): where a cell
is in an expanded line it becomes the color-0 one-hot, else passes the input
through (colors auto-cleared because color-0 one-hot has 0 in ch>=1). The big
(1,9or10,30,30) color tensors are never materialized; all counted intermediates
are <=(30,30). Masks live in float16. Output bool (harness thresholds >0, FREE).
"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task202.onnx"
TASK = 202
F16 = TensorProto.FLOAT16


def build():
    init = [
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([10], np.int64), "i10"),
        numpy_helper.from_array(np.array([9, 30], np.int64), "sh9_30"),
        numpy_helper.from_array(np.array([30, 30], np.int64), "sh30_30"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one16"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero16"),
        # one-hot of color 0: fires only channel 0, broadcasts over H,W
        numpy_helper.from_array(
            np.array([1] + [0] * 9, np.float32).reshape(1, 10, 1, 1), "bg0"),
    ]
    n = [
        # --- small per-row / per-col color presence, straight off fp32 input ---
        helper.make_node("ReduceMax", ["input"], ["rowmax"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["input"], ["colmax"], axes=[2], keepdims=1),
        helper.make_node("Cast", ["rowmax"], ["rowmax16"], to=F16),  # (1,10,30,1)
        helper.make_node("Cast", ["colmax"], ["colmax16"], to=F16),  # (1,10,1,30)
        helper.make_node("Slice", ["rowmax16", "i1", "i10", "i1"], ["rowhas"]),  # (1,9,30,1)
        helper.make_node("Slice", ["colmax16", "i1", "i10", "i1"], ["colhas"]),  # (1,9,1,30)
        # orientation: rowdistinct = sum_k rowhas ; isHoriz if max<=1
        helper.make_node("ReduceSum", ["rowhas"], ["rowdist"], axes=[1], keepdims=0),
        helper.make_node("ReduceMax", ["rowdist"], ["maxrd"], keepdims=0),
        helper.make_node("LessOrEqual", ["maxrd", "one16"], ["isHoriz"]),  # scalar bool
        # zero mask Z as (30,30) f16, and its transpose
        helper.make_node("Slice", ["input", "i0", "i1", "i1"], ["Zf"]),  # (1,1,30,30)
        helper.make_node("Cast", ["Zf"], ["Z16"], to=F16),              # (1,1,30,30) f16
        helper.make_node("Reshape", ["Z16", "sh30_30"], ["Z"]),         # (30,30)
        # reshape has-matrices to (9,30) and pick S = isHoriz?rowhas:colhas
        helper.make_node("Reshape", ["rowhas", "sh9_30"], ["rh"]),
        helper.make_node("Reshape", ["colhas", "sh9_30"], ["ch"]),
        helper.make_node("Where", ["isHoriz", "rh", "ch"], ["S"]),       # (9,30)
        # same-band matrix P = S^T @ S ; OutZ = isHoriz? P@Z : Z@P
        helper.make_node("Transpose", ["S"], ["ST"]),                   # (30,9)
        helper.make_node("MatMul", ["ST", "S"], ["P"]),                # (30,30)
        helper.make_node("MatMul", ["P", "Z"], ["PZ"]),                # (30,30) horizontal
        helper.make_node("MatMul", ["Z", "P"], ["ZP"]),                # (30,30) vertical
        helper.make_node("Where", ["isHoriz", "PZ", "ZP"], ["OutZ2"]),  # (30,30)
        # (30,30) bool mask broadcasts as (1,1,30,30) against input/bg0
        helper.make_node("Greater", ["OutZ2", "zero16"], ["OutZb"]),    # (30,30) bool
        # output: expanded cells -> color-0 one-hot; others -> passthrough input
        helper.make_node("Where", ["OutZb", "bg0", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        n, "t202_band_lines",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    build()
