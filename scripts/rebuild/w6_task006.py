#!/usr/bin/env python3
"""Task 006 minimal rebuild: AND of two 3x3 sub-grids.

Rule (verified 266/266 in numpy): input is always 3x7, channel-1 (color 1) holds
two 3x3 binary grids separated by a column of 5s at col 3. Left grid = cols 0-2,
right grid = cols 4-6. Output is 3x3 with color 2 where BOTH grids have a 1,
else 0 (logical AND).

In one-hot terms: output channel 2 fires at (r,c), r,c in 0-2, iff
input[ch1, r, c] AND input[ch1, r, c+4].

The benchmark one-hot has channel 0 = 1 at background (value-0) cells of the 3x3
grid and channel 2 = 1 at AND cells; everything outside the 3x3 is all-zero
(value 10, cropped). So we must fill BOTH channel 0 and channel 2.

  L    = Slice(input, ch1, rows0-3, cols0-3)  -> (1,1,3,3) f32 (left grid 0/1)
  R    = Slice(input, ch1, rows0-3, cols4-7)  -> (1,1,3,3) f32 (right grid 0/1)
  AND  = Mul(L, R)                             -> (1,1,3,3) f32 (0/1)
  NAND = Sub(one, AND)                         -> (1,1,3,3) f32 (1-AND)
  ch2  = Mul(AND,  A) ; A=onehot(ch2) (1,10,1,1) -> (1,10,3,3)
  ch0  = Mul(NAND, B) ; B=onehot(ch0) (1,10,1,1) -> (1,10,3,3)
  grid = Add(ch0, ch2)                         -> (1,10,3,3) f32
  gb   = Greater(grid, 0)                      -> (1,10,3,3) bool
  out  = Pad(gb, channel/row/col-end)          -> (1,10,30,30) bool (FREE output)
Pad output IS the graph output -> not counted toward memory.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task006.onnx"
TASK = 6


def build():
    # grid[c] = AND*(A-B)[c] + B[c]; A=onehot(ch2), B=onehot(ch0).
    #   c==0: AND*(-1)+1 = 1-AND (background fires when no AND)
    #   c==2: AND*( 1)+0 = AND   (AND fires)
    #   else: 0
    init = [
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "Lstart"),
        numpy_helper.from_array(np.array([2, 3, 3], np.int64), "Lend"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "Laxes"),
        numpy_helper.from_array(np.array([1, 0, 4], np.int64), "Rstart"),
        numpy_helper.from_array(np.array([2, 3, 7], np.int64), "Rend"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        # channel 1 (between ch0 and ch2) = zeros (1,1,3,3)
        numpy_helper.from_array(np.zeros((1, 1, 3, 3), np.float32), "z1"),
        # pads: (1,3,3,3)->(1,10,30,30); c_end=7 adds channels 3..9 as zeros
        # [b0,c0,h0,w0, b1,c1,h1,w1]
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 7, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0.0, np.float32), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "Lstart", "Lend", "Laxes"], ["L"]),
        helper.make_node("Slice", ["input", "Rstart", "Rend", "Laxes"], ["R"]),
        helper.make_node("Mul", ["L", "R"], ["AND"]),       # ch2 grid (1,1,3,3)
        helper.make_node("Sub", ["one", "AND"], ["NAND"]),  # ch0 grid (1,1,3,3)
        helper.make_node("Concat", ["NAND", "z1", "AND"], ["grid"],
                         axis=1),                            # (1,3,3,3)
        helper.make_node("Pad", ["grid", "pads", "padval"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t006_and",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
