#!/usr/bin/env python3
"""Task 75 minimal rebuild: stamp left 3x3 pattern into marked right blocks.

Rule (verified 265/265 in numpy): fixed 9x13 grid. Cols 0:3 hold a 3x3 color
pattern P, col 3 is a separator of 5s, cols 4:13 are a 3x3 supergrid of 3x3
blocks. Each right block (bi,bj) whose CENTER cell (input channel 1 == color 1)
equals 1 gets the pattern P stamped; every other right cell is background (0).
The left region (cols 0:4) is copied unchanged.

The left value grid is fully determined by the pattern: rows 0:3 cols 0:3 = P,
col 3 = 5 (separator), everything else 0. So it is rebuilt from Pval + a constant
separator plane -- no big (1,10,9,4) input slice needed.

The right value grid is an outer product: right[bi*3+u, bj*3+v] = Mk[bi,bj]*P[u,v].
That is exactly a strided ConvTranspose of the 3x3 marker grid using the 3x3
pattern P as the (runtime) kernel -- one node, one (1,1,9,9) tensor.

Graph (opset 12), value-grid -> Equal (output bool, FREE):
  Pslice = Slice(input, rows 0:3, cols 0:3)            (1,10,3,3) f32
  Pval   = Conv(Pslice, [0..9] (1,10,1,1))             (1,1,3,3)  pattern values
  Mk     = Slice(input ch1, rows 1:8:3, cols 5:12:3)   (1,1,3,3)  block centers
  right  = ConvTranspose(Mk, Pval, stride3)            (1,1,9,9)  right value grid
  Lpad   = Pad(Pval, [.,.,6,1], 0)                      (1,1,9,4)  pattern in place
  Lval   = Add(Lpad, sep)                               (1,1,9,4)  + 5-separator col
  full   = Concat([Lval, right], axis=3)                (1,1,9,13) full value grid
  full8  = Cast(full -> uint8)                          (1,1,9,13)
  gpad   = Pad(full8, [.,.,21,17], 99)                  (1,1,30,30) uint8
  output = Equal(gpad, [0..9] uint8 (1,10,1,1))         (1,10,30,30) bool (FREE)

ch0 fires on every value-0 cell inside the grid (background) so non-stamped right
blocks and the empty left cells become background automatically; the pad sentinel
99 matches no color channel, keeping all channels <=0 outside the 9x13 grid.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task075.onnx"
TASK = 75


def build():
    # Conv weight over channels 1..9 (channel 0 contributes 0 -> dropped)
    arange = np.arange(1, 10, dtype=np.float32).reshape(1, 9, 1, 1)
    rng10 = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)
    sep = np.zeros((1, 1, 9, 4), dtype=np.float16)
    sep[0, 0, :, 3] = 5.0
    init = [
        numpy_helper.from_array(arange, "wconv"),
        numpy_helper.from_array(rng10, "rng"),
        numpy_helper.from_array(sep, "sep"),
        # Pslice = input[:, 1:10, 0:3, 0:3]  (drop channel 0)
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "p_st"),
        numpy_helper.from_array(np.array([10, 3, 3], np.int64), "p_en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "p_ax"),
        # Mk = input[:, 1:2, 1:8:3, 5:12:3]
        numpy_helper.from_array(np.array([1, 1, 5], np.int64), "m_st"),
        numpy_helper.from_array(np.array([2, 8, 12], np.int64), "m_en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "m_ax"),
        numpy_helper.from_array(np.array([1, 3, 3], np.int64), "m_sp"),
        # Lpad: (1,1,3,3) -> (1,1,9,4): pad bottom 6 rows, right 1 col
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 6, 1], np.int64), "lpads"),
        numpy_helper.from_array(np.array(0.0, np.float16), "lpadval"),
        # gpad: (1,1,9,13) -> (1,1,30,30); sentinel 99 matches no color
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 17], np.int64), "gpads"),
        numpy_helper.from_array(np.array(99, np.uint8), "gpadval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "p_st", "p_en", "p_ax"],
                         ["Pslice"]),
        helper.make_node("Conv", ["Pslice", "wconv"], ["Pval"]),
        helper.make_node("Slice", ["input", "m_st", "m_en", "m_ax", "m_sp"],
                         ["Mk"]),
        helper.make_node("Cast", ["Pval"], ["Pval16"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["Mk"], ["Mk16"], to=TensorProto.FLOAT16),
        helper.make_node("ConvTranspose", ["Mk16", "Pval16"], ["right"],
                         strides=[3, 3]),
        helper.make_node("Pad", ["Pval16", "lpads", "lpadval"], ["Lpad"]),
        helper.make_node("Add", ["Lpad", "sep"], ["Lval"]),
        helper.make_node("Cast", ["Lval"], ["Lval8"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["right"], ["right8"], to=TensorProto.UINT8),
        helper.make_node("Concat", ["Lval8", "right8"], ["full8"], axis=3),
        helper.make_node("Pad", ["full8", "gpads", "gpadval"], ["gpad"]),
        helper.make_node("Equal", ["gpad", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t075_stamp",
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
          f"cost={mem + params if mem is not None else None} "
          f"points={points if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
