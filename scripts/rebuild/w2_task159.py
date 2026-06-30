#!/usr/bin/env python3
"""Task 159 minimal rebuild: 2-frame with upscaled 3x3 pattern interior.

Rule (verified 265/265 in numpy):
  The input contains (a) a hollow square frame of color 2 with side N in
  {5,8,11,14}, and (b) a single-color 3x3 pattern (color c, never 0/2) at an
  arbitrary location.  The output is an NxN grid whose outer ring is color 2 and
  whose (N-2)x(N-2) interior is the 3x3 pattern upscaled by s=(N-2)/3 (each
  pattern cell -> s x s block).  N = count(2)/4 + 1.  Output sits at the top-left
  of the 30x30 frame; pad region is all-channels-<=0.

Construction (no per-example lookup; coordinate + selection-matrix math):
  presence P (30,30)   = (cell is not 0 and not 2)
  N  = count(color2)/4 + 1 ;  s = (N-2)/3
  pr = first row with P>0 ; pc = first col with P>0     (pattern bbox top-left)
  q(R)        = floor((R-1)/s)            R = arange(30)
  interior(R) = 1 if 1<=R<=N-2 else 0
  A[R,g] = interior(R) * (g == pr + q(R))   (30,30) row-select+upscale
  B[R,g] = interior(R) * (g == pc + q(R))   (30,30) col-select+upscale
  interiorP = A @ P @ B^T                   (30,30) upscaled pattern at top-left
  c  = max over cells of (colorvalue * P)
  border = ring of the NxN box ; onbox = inside NxN box
  V = where(onbox, 2*border + c*interiorP, -1)   sentinel -1 outside box
  output = Equal(V, arange(10))             (free bool output)

All heavy (30,30) tensors are FLOAT16 (values are small ints, exact in fp16;
floor((R-1)/s) and the N/s divisions verified exact in fp16) to halve memory.
Graph is opset 12, ir_version 8.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task159.onnx"
TASK = 159
F16 = TensorProto.FLOAT16


def _conv_w():
    """1x1 conv weight (1,10,1,1) = arange: collapses one-hot to colorvalue plane."""
    return np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)


def build():
    R = np.arange(30, dtype=np.float16)
    init = [
        # 1x1 Conv weight (1,10,1,1)=arange: one-hot -> colorvalue plane (fp32).
        numpy_helper.from_array(_conv_w(), "cvW"),
        # arange(10) for final Equal -> (1,10,1,1)
        numpy_helper.from_array(
            np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "ar10"),
        numpy_helper.from_array(R.reshape(30, 1), "Rcol"),       # (30,1)
        numpy_helper.from_array(R.reshape(1, 30), "Grow"),       # (1,30) global idx
        numpy_helper.from_array((R - np.float16(1)).reshape(30, 1), "Rm1"),
        numpy_helper.from_array(np.float16(1), "one"),
        numpy_helper.from_array(np.float16(2), "two"),
        numpy_helper.from_array(np.float16(4), "four"),
        numpy_helper.from_array(np.float16(3), "three"),
        numpy_helper.from_array(np.float16(-1), "negone"),
        numpy_helper.from_array(np.float16(0), "zero"),
        numpy_helper.from_array(np.float16(99), "big"),
    ]

    nodes = [
        # ---- colorvalue plane via 1x1 Conv -> cast fp16 -> derive P, cnt2 ----
        helper.make_node("Conv", ["input", "cvW"], ["cv4f"]),       # (1,1,30,30) f32
        helper.make_node("Cast", ["cv4f"], ["cv4"], to=F16),        # (1,1,30,30) fp16
        helper.make_node("Squeeze", ["cv4"], ["cv"], axes=[0, 1]),  # (30,30) fp16
        # P = (cv != 0) & (cv != 2)
        helper.make_node("Equal", ["cv", "zero"], ["isz"]),
        helper.make_node("Equal", ["cv", "two"], ["is2"]),
        helper.make_node("Or", ["isz", "is2"], ["notp"]),
        helper.make_node("Not", ["notp"], ["pb"]),                  # (30,30) bool
        helper.make_node("Cast", ["pb"], ["P"], to=F16),           # (30,30) fp16
        # cnt2 = count of color2 cells
        helper.make_node("Cast", ["is2"], ["is2f"], to=F16),
        helper.make_node("ReduceSum", ["is2f"], ["cnt2"], keepdims=0),

        # ---- N, s scalars ----
        helper.make_node("Div", ["cnt2", "four"], ["n0"]),
        helper.make_node("Add", ["n0", "one"], ["N"]),              # N
        helper.make_node("Sub", ["N", "two"], ["nm2"]),
        helper.make_node("Div", ["nm2", "three"], ["s"]),           # s

        # ---- color c = max(colorvalue * P) ----
        helper.make_node("Mul", ["cv", "P"], ["cvP"]),
        helper.make_node("ReduceMax", ["cvP"], ["c"], keepdims=0),  # c

        # ---- pr, pc (first row/col with P>0) ----
        helper.make_node("ReduceMax", ["P"], ["Prow"], axes=[1], keepdims=0),
        helper.make_node("ReduceMax", ["P"], ["Pcol"], axes=[0], keepdims=0),
        helper.make_node("ArgMax", ["Prow"], ["pr_i"], axis=0, keepdims=0),
        helper.make_node("ArgMax", ["Pcol"], ["pc_i"], axis=0, keepdims=0),
        helper.make_node("Cast", ["pr_i"], ["pr"], to=F16),
        helper.make_node("Cast", ["pc_i"], ["pc"], to=F16),

        # ---- q(R) = floor((R-1)/s)  (30,1) ----
        helper.make_node("Div", ["Rm1", "s"], ["qd"]),
        helper.make_node("Floor", ["qd"], ["q"]),                  # (30,1)

        # interior(R) = (R>=1)&(R<=N-2) -> (30,1) bool.  Rows outside interior get
        # target global index 99 (impossible) so their Equal row is all-false.
        helper.make_node("GreaterOrEqual", ["Rcol", "one"], ["ge1"]),
        helper.make_node("LessOrEqual", ["Rcol", "nm2"], ["lenm2"]),
        helper.make_node("And", ["ge1", "lenm2"], ["intb"]),       # (30,1) bool

        # A = (Grow == where(interior, pr+q, 99))  (interior masking folded in)
        helper.make_node("Add", ["q", "pr"], ["grR0"]),
        helper.make_node("Where", ["intb", "grR0", "big"], ["grR"]),
        helper.make_node("Equal", ["Grow", "grR"], ["Ab"]),        # (30,30) bool
        helper.make_node("Cast", ["Ab"], ["A"], to=F16),
        # B = (Grow == where(interior, pc+q, 99))
        helper.make_node("Add", ["q", "pc"], ["gcR0"]),
        helper.make_node("Where", ["intb", "gcR0", "big"], ["gcR"]),
        helper.make_node("Equal", ["Grow", "gcR"], ["Bb"]),
        helper.make_node("Cast", ["Bb"], ["B"], to=F16),

        # interiorP = A @ P @ B^T
        helper.make_node("MatMul", ["A", "P"], ["AP"]),            # (30,30)
        helper.make_node("Transpose", ["B"], ["Bt"], perm=[1, 0]),
        helper.make_node("MatMul", ["AP", "Bt"], ["intP"]),        # (30,30)

        # ---- border / onbox masks ----
        helper.make_node("Less", ["Rcol", "N"], ["rowltb"]),       # (30,1)
        helper.make_node("Less", ["Grow", "N"], ["colltb"]),       # (1,30)
        helper.make_node("And", ["rowltb", "colltb"], ["onboxb"]),  # (30,30)
        helper.make_node("Equal", ["Rcol", "zero"], ["r0"]),
        helper.make_node("Sub", ["N", "one"], ["Nm1"]),
        helper.make_node("Equal", ["Rcol", "Nm1"], ["rN"]),
        helper.make_node("Equal", ["Grow", "zero"], ["c0"]),
        helper.make_node("Equal", ["Grow", "Nm1"], ["cN"]),
        helper.make_node("Or", ["r0", "rN"], ["rb"]),              # (30,1)
        helper.make_node("Or", ["c0", "cN"], ["cb"]),              # (1,30)
        helper.make_node("Or", ["rb", "cb"], ["ringb"]),           # (30,30)
        helper.make_node("And", ["ringb", "onboxb"], ["borderb"]),

        # V = where(border, 2, where(onbox, c*interiorP, -1))
        # border is a subset of onbox, so the nesting is exact and disjoint.
        helper.make_node("Mul", ["intP", "c"], ["interC"]),        # (30,30)
        helper.make_node("Where", ["onboxb", "interC", "negone"], ["Vin"]),
        helper.make_node("Where", ["borderb", "two", "Vin"], ["V"]),

        # ---- output = Equal(V, arange10) directly to (1,10,30,30) ----
        helper.make_node("Unsqueeze", ["V"], ["V1"], axes=[0, 1]),  # (1,1,30,30)
        helper.make_node("Equal", ["V1", "ar10"], ["output"]),     # (1,10,30,30)
    ]

    graph = helper.make_graph(
        nodes, "t159_frame_upscale",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
