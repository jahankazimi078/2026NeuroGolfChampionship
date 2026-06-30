#!/usr/bin/env python3
"""Task 297 minimal rebuild: vertical cyclic fill of the color sequence.

Rule (verified 265/265 in numpy): the input is H x W with H = 2*W+2. Row 0 holds
a color sequence seq[0..W-1] (one color per column), row 1 is all 5s. Every row r
for r>=2 is filled uniformly with color seq[(r-2) mod W]. So the bottom block
(rows 2..H-1, exactly 2*W rows) is the sequence read DOWN the rows, cycling with
period W, broadcast across all columns. Rows 0,1 are copied unchanged.

Golf strategy (task239-style): build a single (1,1,30,30) uint8 colour-index map
M (never a full (1,10,30,30) intermediate), then the FREE output is
Equal(M, [0..9]). Pad cells get sentinel 99 so they match no channel.

  row0   = Slice(input, rows 0:1)            (1,10,1,30) f32
  wr     = Mul(row0, [0..9])                  (1,10,1,30) f32
  colf   = ReduceSum(wr, axis1)               (1,1,1,30)  colour of each row-0 col
  colu   = Cast(colf -> uint8)
  colp   = Greater(ReduceSum(input,[1,2]),0)  (1,1,1,30)  column present
  w      = ReduceSum(Cast(colp,int64))         ()  = W
  cols   = Mod(kidx[0..27], w)                (28,)  (r-2) mod W
  gbot   = Gather(colu, cols, axis=3)         (1,1,1,28)
  gbotT  = Transpose -> (1,1,28,1)
  botE   = Expand(gbotT, (1,1,28,30)) uint8   bottom block, col-constant
  M      = Concat(colu, row1=5, botE, axis=2) (1,1,30,30) uint8
  pres   = Greater(ReduceSum(input,[1]),0)    (1,1,30,30) bool
  Mp     = Where(pres, M, 99)                 (1,1,30,30) uint8
  output = Equal(Mp, [0..9](1,10,1,1))        (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task297.onnx"
TASK = 297


def build():
    init = [
        numpy_helper.from_array(np.array([0], np.int64), "z"),
        numpy_helper.from_array(np.array([1], np.int64), "one"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.arange(28, dtype=np.int64), "kidx"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "convw"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "chu"),
        numpy_helper.from_array(
            np.full((1, 1, 1, 30), 5, np.uint8), "row1"),
        numpy_helper.from_array(np.array([1, 1, 28, 30], np.int64), "botshape"),
        numpy_helper.from_array(np.array(99, np.uint8), "sent"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "z", "one", "ax2"], ["row0"]),
        helper.make_node("Conv", ["row0", "convw"], ["colf"]),
        helper.make_node("Cast", ["colf"], ["colu"], to=TensorProto.UINT8),
        # W
        helper.make_node("ReduceSum", ["input"], ["csum"], axes=[1, 2],
                         keepdims=1),
        helper.make_node("Greater", ["csum", "zerof"], ["colp"]),
        helper.make_node("Cast", ["colp"], ["colpi"], to=TensorProto.INT64),
        helper.make_node("ReduceSum", ["colpi"], ["w"], keepdims=0),
        helper.make_node("Mod", ["kidx", "w"], ["cols"], fmod=0),
        # bottom block
        helper.make_node("Gather", ["colu", "cols"], ["gbot"], axis=3),
        helper.make_node("Transpose", ["gbot"], ["gbotT"], perm=[0, 1, 3, 2]),
        helper.make_node("Expand", ["gbotT", "botshape"], ["botE"]),
        # colour map
        helper.make_node("Concat", ["colu", "row1", "botE"], ["M"], axis=2),
        # present mask from row/col presence (no full f32 reduce)
        helper.make_node("ReduceSum", ["input"], ["rsum"], axes=[1, 3],
                         keepdims=1),                       # (1,1,30,1) f32
        helper.make_node("Greater", ["rsum", "zerof"], ["rowp"]),
        helper.make_node("And", ["rowp", "colp"], ["pres"]),  # (1,1,30,30) bool
        helper.make_node("Where", ["pres", "M", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "chu"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t297_cyclic_fill",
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
          f"cost={None if mem is None else mem + params} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
