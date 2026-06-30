#!/usr/bin/env python3
"""Task 121 minimal rebuild: extract the 3x3 shape that contains the marker 8.

Rule (verified 266/266 in numpy): each input holds several disjoint 3x3 colored
shapes; exactly one shape carries an 8 at its center. The output (always 3x3) is
that marked shape, with the center 8 recolored to the shape's own color.
Equivalently: locate the single 8, take the 3x3 block centered on it; empty cells
stay color 0, the shape-color cells stay, and the center (8) becomes the shape
color (the unique nonzero, non-8 color present in the block). Works for an 8 at
any interior position (no hard-coded sizes/colors/positions).

Static-shape graph (opset 12). The block is gathered with two Gathers whose
index VALUES are dynamic but whose index SHAPES are static (so every tensor keeps
a static shape); the marker's column is derived from the row-gathered slab, so
only one full reduction of the input is needed:
  rs   = ReduceSum(input over W)                 (1,10,30)
  Rvec = rs[:,8]                                 (1,1,30) row one-hot of 8
  r8   = ArgMax(Rvec) ; ridx = r8 + [-1,0,1]     (3,)
  G    = Gather(input, ridx, axis=2)             (1,10,3,30)  the 3 marker rows
  Cvec = ReduceSum(G[:,8] over its rows)         (1,1,30) col one-hot of 8
  c8   = ArgMax(Cvec) ; cidx = c8 + [-1,0,1]     (3,)
  blk  = Gather(G, cidx, axis=3)                 (1,10,3,3)  the marker's 3x3 block
Recolor (verified), all in bool to keep tensors tiny:
  bg   = blk channel-0 > 0                        empty cells of the block
  onmask = Not(bg)                                on cells (shape colour + center)
  wb   = (ReduceSum(blk) > 0) AND wmask           shape-colour one-hot (wmask zeros
                                                  channels 0 and 8)
  out  = (onmask AND wb)  OR  (bg AND e0)         shape channel = on-mask,
                                                  channel 0 = empty, all else 0
Cast to uint8, Pad to 30x30 (free output).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task121.onnx"
TASK = 121


def build():
    wmask = np.array([0, 1, 1, 1, 1, 1, 1, 1, 0, 1], np.bool_).reshape(1, 10, 1, 1)
    e0 = np.zeros((1, 10, 1, 1), np.bool_)
    e0[0, 0, 0, 0] = True
    init = [
        numpy_helper.from_array(np.array([0], np.int64), "zeroi"),
        numpy_helper.from_array(np.array([8], np.int64), "c8i"),
        numpy_helper.from_array(np.array([9], np.int64), "c9i"),
        numpy_helper.from_array(np.array([1], np.int64), "one"),
        numpy_helper.from_array(np.array([-1, 0, 1], np.int64), "off3"),
        numpy_helper.from_array(np.array([0.0], np.float32), "zerof"),
        numpy_helper.from_array(wmask, "wmask"),
        numpy_helper.from_array(e0, "e0"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "zerou8"),
    ]
    nodes = [
        # locate the marker's row
        helper.make_node("ReduceSum", ["input"], ["rs"], axes=[3], keepdims=0),  # (1,10,30)
        helper.make_node("Slice", ["rs", "c8i", "c9i", "one"], ["Rvec"]),        # (1,1,30)
        helper.make_node("ArgMax", ["Rvec"], ["r8"], axis=2, keepdims=1),        # (1,1,1)
        helper.make_node("Reshape", ["r8", "one"], ["r8f"]),                     # (1,)
        helper.make_node("Add", ["r8f", "off3"], ["ridx"]),                      # (3,)
        helper.make_node("Gather", ["input", "ridx"], ["G"], axis=2),            # (1,10,3,30)
        # derive the marker's column from the row slab
        helper.make_node("Slice", ["G", "c8i", "c9i", "one"], ["G8"]),           # (1,1,3,30)
        helper.make_node("ReduceSum", ["G8"], ["Cvec"], axes=[2], keepdims=0),   # (1,1,30)
        helper.make_node("ArgMax", ["Cvec"], ["c8"], axis=2, keepdims=1),        # (1,1,1)
        helper.make_node("Reshape", ["c8", "one"], ["c8f"]),                     # (1,)
        helper.make_node("Add", ["c8f", "off3"], ["cidx"]),                      # (3,)
        helper.make_node("Gather", ["G", "cidx"], ["blk"], axis=3),              # (1,10,3,3)
        # recolor entirely in bool: shape channel = on-mask, channel 0 = bg, else 0
        helper.make_node("Slice", ["blk", "zeroi", "one", "one"], ["bgf"]),      # (1,1,3,3) bg cells
        helper.make_node("Greater", ["bgf", "zerof"], ["bg"]),                   # (1,1,3,3) bool
        helper.make_node("Not", ["bg"], ["onmask"]),                             # on cells incl center
        helper.make_node("ReduceSum", ["blk"], ["bsum"], axes=[2, 3], keepdims=1),  # (1,10,1,1)
        helper.make_node("Greater", ["bsum", "zerof"], ["bpos"]),                # (1,10,1,1) bool
        helper.make_node("And", ["bpos", "wmask"], ["wb"]),                      # shape-color one-hot
        helper.make_node("And", ["onmask", "wb"], ["shape_part"]),               # (1,10,3,3) bool
        helper.make_node("And", ["bg", "e0"], ["bg_part"]),                      # (1,10,3,3) bool
        helper.make_node("Or", ["shape_part", "bg_part"], ["thrb"]),             # (1,10,3,3) bool
        helper.make_node("Cast", ["thrb"], ["thr"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["thr", "pads", "zerou8"], ["output"]),          # uint8 free
    ]
    graph = helper.make_graph(
        nodes, "t121_marker_shape",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])],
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
