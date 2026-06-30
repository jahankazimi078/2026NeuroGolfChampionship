#!/usr/bin/env python3
"""Task 292 minimal rebuild: recolor 4->6 at columns where col%3==0.

Rule (verified 28/28 in numpy): inputs are 3xW grids (W in 10..20) containing
only colors 0 and 4. Output is identical except every cell that is color 4 and
sits in a column c with c%3==0 becomes color 6. Everything else unchanged.

Per-cell rule (not per-column): out[r,c] = 6 if in[r,c]==4 and c%3==0
                                else in[r,c].

Graph (opset 12). Builds a tiny uint8 colour-index map over the 3x30 active
region, pads the unused rows with a sentinel, and fires the output channels
for free via a single Equal against a (1,10,1,1) range constant:

  m4f  = Slice(input, ch4, rows0:3)         (1,1,3,30) f32  4-mask
  p0f  = Slice(input, ch0, rows0:3)         (1,1,3,30) f32  background-mask
  presf= Add(m4f, p0f)                      (1,1,3,30) f32  present (1 inside grid)
  m4b  = Cast(m4f  -> bool)                  (1,1,3,30) bool
  presb= Cast(presf-> bool)                 (1,1,3,30) bool
  inner= Where(m4b, cv, z0)                 (1,1,3,30) uint8  cv= 6 if c%3==0 else 4
  M    = Where(presb, inner, sent)          (1,1,3,30) uint8  sentinel outside grid
  Mp   = Pad(M, rows3->30, sent)            (1,1,30,30) uint8
  out  = Equal(Mp, rng=[0..9](1,10,1,1))    (1,10,30,30) bool  (FREE output)

Channel c fires iff Mp==c: ch0 inside background, ch4 unchanged 4-cells,
ch6 recoloured cells; sentinel 99 matches nothing so pad region is all-false.
Inputs only ever contain colours 0 and 4, so present == ch0 OR ch4 == add of
the two one-hot slices.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task292.onnx"
TASK = 292
SENT = 99


def build():
    cv = np.where(np.arange(30) % 3 == 0, 6, 4).astype(np.uint8).reshape(1, 1, 1, 30)
    init = [
        # Slice params for channel 4 (rows 0:3)
        numpy_helper.from_array(np.array([4, 0], np.int64), "s4_starts"),
        numpy_helper.from_array(np.array([5, 3], np.int64), "s4_ends"),
        numpy_helper.from_array(np.array([1, 2], np.int64), "s_axes"),
        # Slice params for channel 0 (rows 0:3)
        numpy_helper.from_array(np.array([0, 0], np.int64), "s0_starts"),
        numpy_helper.from_array(np.array([1, 3], np.int64), "s0_ends"),
        # colour-value-if-4 and constants
        numpy_helper.from_array(cv, "cv"),
        numpy_helper.from_array(np.array(0, np.uint8), "z0"),
        numpy_helper.from_array(np.array(SENT, np.uint8), "sent"),
        # Pad rows 3 -> 30 (axes order N,C,H,W): begin/end
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 0], np.int64), "pads"),
        # per-channel range for the free Equal
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s4_starts", "s4_ends", "s_axes"], ["m4f"]),
        helper.make_node("Slice", ["input", "s0_starts", "s0_ends", "s_axes"], ["p0f"]),
        helper.make_node("Cast", ["m4f"], ["m4b"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["p0f"], ["p0b"], to=TensorProto.BOOL),
        helper.make_node("Or", ["m4b", "p0b"], ["presb"]),
        helper.make_node("Where", ["m4b", "cv", "z0"], ["inner"]),
        helper.make_node("Where", ["presb", "inner", "sent"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t292_recolor",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
