#!/usr/bin/env python3
"""Task 199 minimal rebuild.

Rule (verified 266/266 in numpy against the exact one-hot harness semantics):
A single nonzero marker of color C sits at (r, c) on an HxW grid (marker never
on the last row).  The output:
  * moves the marker down one row, to (r+1, c);
  * fills every cell in rows 0..r whose column has the SAME PARITY as c with
    color 4;
  * everything else (incl. the marker's old cell) is background 0.
Out-of-grid (padding) cells emit no channel.

Golfed construction (opset 12).  Memory kept tiny by working in uint8/bool and
in (30,) projections; the only 30x30 tensors are uint8 (900B) or bool (900B):
  g8     = Cast(Conv1x1(input,[0..9]), uint8)   (1,1,30,30) uint8  900B  (=C at marker)
  mrow   = ReduceSum(g8, axes=[1,3])            (1,30) i32   marker row, =C at r
  mcol   = ReduceSum(g8, axes=[1,2])            (1,30) i32   marker col, =C at c
  C8     = ReduceMax over g8                    scalar uint8
  r,c    = ReduceSum(Greater(.,0)*arange)       scalar i32
  rowcnt = ReduceSum(input, axes=[1,3])         (1,30) f32   cells/row -> H
  colcnt = ReduceSum(input, axes=[1,2])         (1,30) f32   cells/col -> W
  fill4  = (I<=r) & (J%2==c%2)                   (30,30) bool   (J%2 precomputed)
  marker = (I==r+1) & (J==c)                     (30,30) bool
  ingrid = (I<H) & (J<W)                         (30,30) bool
  M      = Where(marker, C8,
             Where(fill4, 4,
               Where(ingrid, 0, 255)))           (30,30) uint8  900B
  out    = Equal(M(1,1,30,30), [0..9](1,10,1,1)) (1,10,30,30) bool  FREE output
Channel ch fires iff M==ch; sentinel 255 matches nothing so padding emits none.
fill4 and marker are disjoint (fill4 only rows<=r, marker at row r+1).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task199.onnx"
TASK = 199


def build():
    ar = np.arange(30, dtype=np.int32)
    # row-projection conv: out(0,r,0) = sum_{k,j} input[k,r,j]*k = value-plane row sum
    wrow = np.zeros((1, 10, 1, 30), np.float32)
    wrow[0, :, 0, :] = np.arange(10, dtype=np.float32)[:, None]
    # col-projection conv: out(0,0,c) = sum_{k,i} input[k,i,c]*k = value-plane col sum
    wcol = np.zeros((1, 10, 30, 1), np.float32)
    wcol[0, :, :, 0] = np.arange(10, dtype=np.float32)[:, None]
    init = [
        numpy_helper.from_array(wrow, "wrow"),
        numpy_helper.from_array(wcol, "wcol"),
        numpy_helper.from_array(ar.reshape(1, 1, 30, 1), "I"),   # (1,1,30,1) i64
        numpy_helper.from_array(ar.reshape(1, 1, 1, 30), "J"),   # (1,1,1,30) i64
        numpy_helper.from_array((ar % 2).reshape(1, 1, 1, 30), "Jpar"),  # i64
        numpy_helper.from_array(np.array(1, np.int64), "oi"),
        numpy_helper.from_array(np.array(2, np.int64), "ti"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zf"),
        numpy_helper.from_array(np.array(4, np.uint8), "four"),
        numpy_helper.from_array(np.array(0, np.uint8), "zu"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # marker row / col value-plane projections (no 30x30 intermediate)
        helper.make_node("Conv", ["input", "wrow"], ["mrowp"]),  # (1,1,30,1)=C at r
        helper.make_node("Conv", ["input", "wcol"], ["mcolp"]),  # (1,1,1,30)=C at c
        helper.make_node("ReduceMax", ["mrowp"], ["Cf"], keepdims=0),  # marker color
        helper.make_node("Cast", ["Cf"], ["C8"], to=TensorProto.UINT8),
        # r, c via argmax of the (single-spike) projections (keepdims for broadcast)
        helper.make_node("ArgMax", ["mrowp"], ["r"], axis=2, keepdims=1),  # (1,1,1,1)
        helper.make_node("ArgMax", ["mcolp"], ["c"], axis=3, keepdims=1),  # (1,1,1,1)
        # grid extent masks straight from per-row / per-col cell counts
        helper.make_node("ReduceSum", ["input"], ["rowcnt"],
                         axes=[1, 3], keepdims=1),                # (1,1,30,1)
        helper.make_node("ReduceSum", ["input"], ["colcnt"],
                         axes=[1, 2], keepdims=1),                # (1,1,1,30)
        helper.make_node("Greater", ["rowcnt", "zf"], ["rowin"]),  # (1,1,30,1) bool
        helper.make_node("Greater", ["colcnt", "zf"], ["colin"]),  # (1,1,1,30) bool
        helper.make_node("And", ["rowin", "colin"], ["ingrid"]),   # (1,1,30,30) bool
        # fill4 = (I<=r) & (Jpar == c%2)
        helper.make_node("LessOrEqual", ["I", "r"], ["rowfill"]),       # (1,1,30,1)
        helper.make_node("Mod", ["c", "ti"], ["cpar"]),                 # (1,1,1,1)
        helper.make_node("Equal", ["Jpar", "cpar"], ["parity"]),        # (1,1,1,30)
        helper.make_node("And", ["rowfill", "parity"], ["fill4"]),      # (1,1,30,30)
        # marker = (I==r+1) & (J==c)
        helper.make_node("Add", ["r", "oi"], ["r1"]),
        helper.make_node("Equal", ["I", "r1"], ["markrow"]),            # (1,1,30,1)
        helper.make_node("Equal", ["J", "c"], ["markcol"]),             # (1,1,1,30)
        helper.make_node("And", ["markrow", "markcol"], ["marker"]),    # (1,1,30,30)
        # content = Where(marker, C, Where(fill4, 4, 0)); then gate by ingrid
        helper.make_node("Where", ["fill4", "four", "zu"], ["m1"]),     # (1,1,30,30) u8
        helper.make_node("Where", ["marker", "C8", "m1"], ["content"]), # (1,1,30,30) u8
        helper.make_node("Where", ["ingrid", "content", "sent"], ["M"]),  # (1,1,30,30) u8
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t199",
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
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points if points is not None else None}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
