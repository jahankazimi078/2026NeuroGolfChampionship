#!/usr/bin/env python3
"""Task 176 minimal rebuild: fixed zigzag + 4-overlay, truncated to width W.

Rule (verified 25/25 in numpy): the input is always a fixed 3-row zigzag of 2s
(period 8 in columns) truncated to width W; the output is a fixed pattern adding
4s (period 12 in columns) inside alternating valleys, also truncated to width W.
Both H==3 always. So output == canon[:, :W] where canon is the fixed 3x30 pattern
(LCM(8,12)=24 base block tiled to 30). W is recovered as the count of columns that
contain any nonzero input (each in-grid column holds exactly one 2).

Graph (opset 12), ~99 params / ~1140 B intermediates (cost ~1239):
  colsum  = ReduceSum(input, axes=[1,2])   (1,30)  f32   per-column cell count
  colmask = Greater(colsum, 0)             (1,30)  bool  cols 0..W-1 = True
  M3      = Where(colmask, CANON, sent)    (3,30)  uint8 canon labels in-grid, sent elsewhere
  Mpad    = Pad(M3, bottom 27, sent)       (30,30) uint8
  output  = Equal(Mpad, rng[0..9])         (1,10,30,30) bool  (FREE output)
channel c fires iff Mpad==c; sentinel 200 (not in {0,2,4}) matches nothing, so
cols>=W and rows>=3 stay all-false (pad region <=0). channel 0 fires on in-grid
background (canon==0) as required.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task176.onnx"
TASK = 176
SENT = 200

# canonical 3x30 output pattern (period-24 block tiled), colors 0/2/4
_BASE = np.array([
    [2, 0, 0, 0, 2, 4, 4, 4, 2, 0, 0, 0, 2, 0, 0, 0, 2, 4, 4, 4, 2, 0, 0, 0],
    [4, 2, 0, 2, 0, 2, 4, 2, 0, 2, 0, 2, 4, 2, 0, 2, 0, 2, 4, 2, 0, 2, 0, 2],
    [4, 4, 2, 0, 0, 0, 2, 0, 0, 0, 2, 4, 4, 4, 2, 0, 0, 0, 2, 0, 0, 0, 2, 4],
], dtype=np.uint8)
CANON = _BASE[:, np.arange(30) % 24]  # (3,30) uint8


def build():
    init = [
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(CANON, "canon"),
        numpy_helper.from_array(np.array(SENT, np.uint8), "sent"),
        # Pad pads for rank-2 (3,30): [top, left, bottom, right]
        numpy_helper.from_array(np.array([0, 0, 27, 0], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["colsum"],
                         axes=[1, 2], keepdims=0),
        helper.make_node("Greater", ["colsum", "zero"], ["colmask"]),
        helper.make_node("Where", ["colmask", "canon", "sent"], ["M3"]),
        helper.make_node("Pad", ["M3", "pads", "sent"], ["Mpad"]),
        helper.make_node("Equal", ["Mpad", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t176_zigzag",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
