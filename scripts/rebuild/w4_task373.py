#!/usr/bin/env python3
"""Task 373 minimal rebuild: column-parity row swap on a 2x6 grid.

Rule (verified 75/75 in numpy on train+test+arc-gen): every example is a
2-row x 6-col grid whose two rows are each a solid color (row 0 = color A,
row 1 = color B). The output keeps even columns (0,2,4) as-is and swaps the
two rows on odd columns (1,3,5), i.e. out[r,c] = in[r,c] if c even else
in[1-r,c]. (Equivalently: a per-column-parity flip of the two rows.)

Graph (opset 16, ir 8) -- structurally identical floor to the prior best but
one initializer lighter:
  region = GridSample(input, grid)   (1,10,2,6) f32  <- samples src row
                                                       r if c even else 1-r,
                                                       src col = c.  This is
                                                       the ONLY counted
                                                       intermediate (480 B).
  output = Pad(region, pads)         (1,10,30,30)     FREE graph output; pads
                                                       to bottom/right with 0
                                                       (matches the all-zero
                                                       pad region of the
                                                       benchmark one-hot).

The prior model used the same two ops but carried a separate constant_value
initializer for Pad; opset>=11 Pad defaults constant_value to 0, so dropping
it removes 1 param (params 33 -> 32) for the same 480 B intermediate.
params = grid(24) + pads(8) = 32 ; mem = 480 ; cost = 512 (< 513).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task373.onnx"
TASK = 373
H = W = 30
OH, OW = 2, 6


def _norm(p, size):
    # inverse of GridSample pixel mapping (align_corners=0):
    #   pixel = ((g + 1) * size - 1) / 2  =>  g = (2*p + 1)/size - 1
    return (2.0 * p + 1.0) / size - 1.0


def build():
    grid = np.zeros((1, OH, OW, 2), dtype=np.float32)
    for r in range(OH):
        for c in range(OW):
            srow = r if c % 2 == 0 else 1 - r   # swap the two rows on odd cols
            scol = c
            grid[0, r, c, 0] = _norm(scol, W)   # x (width)
            grid[0, r, c, 1] = _norm(srow, H)   # y (height)

    init = [
        numpy_helper.from_array(grid, "grid"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, H - OH, W - OW], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("GridSample", ["input", "grid"], ["region"],
                         align_corners=0, mode="nearest",
                         padding_mode="zeros"),
        # Pad with default constant_value (0) -> no extra initializer.
        helper.make_node("Pad", ["region", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t373_colparity_rowswap",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 16)])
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
