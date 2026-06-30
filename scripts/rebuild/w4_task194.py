#!/usr/bin/env python3
"""Task 194 minimal rebuild: 2x2 rotational tiling of a 3x3 grid.

Rule (verified 266/266 in numpy): every input is 3x3, output is 6x6 made of four
quadrants, each a rotation of the input:
  TL = rot0 (identity), TR = rot90 clockwise, BL = rot90 counter-clockwise,
  BR = rot180.
Equivalently each output cell maps to one source cell of the flattened 3x3 via a
fixed length-36 index (computed from the four rotations).

Graph (opset 12), tiny intermediates (all uint8 except the 3x3 slice):
  s   = Slice(input, top-left 3x3)        (1,10,3,3) f32  (90 elems)
  sc  = Cast(s -> uint8)                   (1,10,3,3) u8
  f   = Reshape(sc, [1,10,9])              (1,10,9)   u8
  g   = Gather(f, idx36, axis=2)           (1,10,36)  u8   rotational remap
  r   = Reshape(g, [1,10,6,6])             (1,10,6,6) u8
  out = Pad(r, top-left 6x6 -> 30x30, 0)   (1,10,30,30) u8  (FREE output)
Pad fills the region outside 6x6 with 0 so all channels are <=0 there; inside,
exactly one channel per cell is 1 (one-hot preserved from input).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task194.onnx"
TASK = 194


def gather_index():
    src = np.arange(9).reshape(3, 3)
    TL = src
    TR = np.rot90(src, 3)   # clockwise
    BL = np.rot90(src, 1)   # counter-clockwise
    BR = np.rot90(src, 2)   # 180
    out = np.vstack([np.hstack([TL, TR]), np.hstack([BL, BR])])
    return out.astype(np.int64)  # (6,6) index -> Gather emits (1,10,6,6) directly


def build():
    idx = gather_index()
    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "sl_start"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "sl_end"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "sl_axes"),
        numpy_helper.from_array(np.array([1, 10, 9], np.int64), "sh9"),
        numpy_helper.from_array(idx, "idx36"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 24], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sl_start", "sl_end", "sl_axes"],
                         ["s"]),
        helper.make_node("Cast", ["s"], ["sc"], to=TensorProto.UINT8),
        helper.make_node("Reshape", ["sc", "sh9"], ["f"]),
        helper.make_node("Gather", ["f", "idx36"], ["r"], axis=2),
        helper.make_node("Pad", ["r", "pads", "padval"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t194_rot_tile",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
