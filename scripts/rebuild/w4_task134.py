#!/usr/bin/env python3
"""Task 134 minimal rebuild: 3x3 block-grid -> recolored 3x3 output.

Rule (verified 266/266 in numpy on train+test+arc-gen):
  Input has exactly TWO nonzero colors. One ("block") draws a 3x3 grid of solid
  square cells (cell size cs in 2..6, contiguous, varying bbox position); some
  cells full, some empty. The other ("scatter") is sparse noise. Output is a 3x3
  grid: cell (r,c) = scatter color if block cell (r,c) is filled, else color 0.

  The two candidate colors are the two present nonzero colors (TopK-2 by pixel
  count). Block color = candidate with the higher bounding-box FILL RATIO
  count/(bbox area) (block cells are solid -> ratio >=0.33; scatter is sparse ->
  ratio <=0.093; min gap 0.26, principled and transfers). Scatter color = the
  other candidate. 3x3 pattern sampled from the block channel at each cell's
  top-left corner: m[y0+r*csy, x0+c*csx] from the block-color bbox (y0,y1,x0,x1),
  csy=(y1-y0+1)//3, csx=(x1-x0+1)//3. Output cell = scatter color where filled,
  color 0 where empty (channel 0 fires); pad region uses sentinel 255 so it stays
  empty and crops to the 3x3 grid.

Graph (opset 12). Per-channel presence (ReduceSum) gives pixel counts; per-channel
row/col-any (ReduceMax over W / H) give bboxes; only the chosen block channel is
materialized as a (1,1,30,30) mask for sampling, so no 10-channel f32 spatial
tensor is kept. Final Equal -> bool output (FREE). No banned ops, all shapes
static. wrong=0, cost (mem+params) = 8898 vs base 12380.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task134.onnx"
TASK = 134


def build():
    init = [
        numpy_helper.from_array(np.array([2, 30], np.int64), "shp2_30"),
        numpy_helper.from_array(np.array([10], np.int64), "shp10"),
        numpy_helper.from_array(np.array([2], np.int64), "k2"),
        # channel range (1,10,1,1) uint8 for final Equal
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "chr4d"),
        numpy_helper.from_array(
            np.array([0] + [1] * 9, np.float32).reshape(1, 10), "colmask"),
        numpy_helper.from_array(np.array([0, 1, 2], np.int64), "step012"),
        numpy_helper.from_array(np.array([1], np.int64), "one64"),
        numpy_helper.from_array(np.array([3], np.int64), "three64"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads4"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.array(0, np.int64), "i0"),
        numpy_helper.from_array(np.array(1, np.int64), "i1"),
    ]

    nodes = [
        # ---- the two present nonzero colors (TopK by presence count) ----
        helper.make_node("ReduceSum", ["input"], ["pres0"], axes=[2, 3], keepdims=0),  # (1,10)
        helper.make_node("Mul", ["pres0", "colmask"], ["pres"]),   # zero color0
        helper.make_node("Reshape", ["pres", "shp10"], ["pres1"]), # (10,)
        helper.make_node("TopK", ["pres1", "k2"], ["pv", "pidx"], axis=0),  # (2,) each
        # cnt per candidate = presence count at the candidate colors (reuse pres1)
        helper.make_node("Gather", ["pres1", "pidx"], ["cnt"]),       # (2,) pixel counts

        # ---- per-candidate bbox from all-channel row/col presence ----
        helper.make_node("ReduceMax", ["input"], ["rowanyA"], axes=[3], keepdims=0),  # (1,10,30)
        helper.make_node("ReduceMax", ["input"], ["colanyA"], axes=[2], keepdims=0),  # (1,10,30)
        helper.make_node("Gather", ["rowanyA", "pidx"], ["rowany4"], axis=1),  # (1,2,30)
        helper.make_node("Gather", ["colanyA", "pidx"], ["colany4"], axis=1),  # (1,2,30)
        helper.make_node("Reshape", ["rowany4", "shp2_30"], ["rowany"]),  # (2,30)
        helper.make_node("Reshape", ["colany4", "shp2_30"], ["colany"]),  # (2,30)
        helper.make_node("ArgMax", ["rowany"], ["y0v"], axis=1, keepdims=0, select_last_index=0),  # (2,)
        helper.make_node("ArgMax", ["rowany"], ["y1v"], axis=1, keepdims=0, select_last_index=1),
        helper.make_node("ArgMax", ["colany"], ["x0v"], axis=1, keepdims=0, select_last_index=0),
        helper.make_node("ArgMax", ["colany"], ["x1v"], axis=1, keepdims=0, select_last_index=1),
        helper.make_node("Sub", ["y1v", "y0v"], ["dyv"]),
        helper.make_node("Add", ["dyv", "one64"], ["hyv"]),            # (2,) bbox height
        helper.make_node("Sub", ["x1v", "x0v"], ["dxv"]),
        helper.make_node("Add", ["dxv", "one64"], ["hxv"]),           # (2,) bbox width
        helper.make_node("Mul", ["hyv", "hxv"], ["areav"]),           # (2,) bbox area int64
        helper.make_node("Cast", ["areav"], ["areafv"], to=TensorProto.FLOAT),

        # ---- block = candidate with higher fill ratio cnt/area ----
        # cnt[0]*area[1] > cnt[1]*area[0]  (cross products, no division)
        helper.make_node("Gather", ["cnt", "i0"], ["cnt0"]),
        helper.make_node("Gather", ["cnt", "i1"], ["cnt1"]),
        helper.make_node("Gather", ["areafv", "i0"], ["a0"]),
        helper.make_node("Gather", ["areafv", "i1"], ["a1"]),
        helper.make_node("Mul", ["cnt0", "a1"], ["lhs"]),
        helper.make_node("Mul", ["cnt1", "a0"], ["rhs"]),
        helper.make_node("Greater", ["lhs", "rhs"], ["b0"]),          # () slot0 is block
        helper.make_node("Where", ["b0", "i0", "i1"], ["bslot"]),     # () block slot
        helper.make_node("Where", ["b0", "i1", "i0"], ["sslot"]),     # () scatter slot
        helper.make_node("Reshape", ["bslot", "one64"], ["bslot1"]),
        helper.make_node("Reshape", ["sslot", "one64"], ["sslot1"]),
        helper.make_node("Gather", ["pidx", "sslot1"], ["sc1"]),      # (1,) scatter color int64
        # block bbox quantities
        helper.make_node("Gather", ["y0v", "bslot1"], ["y0"]),        # (1,)
        helper.make_node("Gather", ["y1v", "bslot1"], ["y1"]),
        helper.make_node("Gather", ["x0v", "bslot1"], ["x0"]),
        helper.make_node("Gather", ["x1v", "bslot1"], ["x1"]),

        # ---- cell sizes ----
        helper.make_node("Sub", ["y1", "y0"], ["dy"]),
        helper.make_node("Add", ["dy", "one64"], ["hy"]),
        helper.make_node("Div", ["hy", "three64"], ["csy"]),
        helper.make_node("Sub", ["x1", "x0"], ["dx"]),
        helper.make_node("Add", ["dx", "one64"], ["hx"]),
        helper.make_node("Div", ["hx", "three64"], ["csx"]),

        # ---- index vectors ----
        helper.make_node("Mul", ["csy", "step012"], ["rstep"]),
        helper.make_node("Add", ["rstep", "y0"], ["ridx"]),
        helper.make_node("Mul", ["csx", "step012"], ["cstep"]),
        helper.make_node("Add", ["cstep", "x0"], ["cidx"]),

        # ---- block channel mask -> sample 3x3 ----
        helper.make_node("Gather", ["pidx", "bslot1"], ["bcolor"]),    # (1,) block color
        helper.make_node("Gather", ["input", "bcolor"], ["bm"], axis=1),  # (1,1,30,30) f32
        helper.make_node("Gather", ["bm", "ridx"], ["mr"], axis=2),    # (1,1,3,30)
        helper.make_node("Gather", ["mr", "cidx"], ["sub3"], axis=3),  # (1,1,3,3) block pattern

        # ---- color map K = pattern * scatter color, padded, one-hot via Equal ----
        helper.make_node("Cast", ["sc1"], ["scf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["sub3", "scf"], ["Kf"]),             # (1,1,3,3) f32
        helper.make_node("Cast", ["Kf"], ["Ku4"], to=TensorProto.UINT8),  # (1,1,3,3)
        helper.make_node("Pad", ["Ku4", "pads4", "sent"], ["Kp4"]),   # (1,1,30,30)
        helper.make_node("Equal", ["Kp4", "chr4d"], ["output"]),      # (1,10,30,30) bool
    ]

    graph = helper.make_graph(
        nodes, "t134_blockgrid",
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
