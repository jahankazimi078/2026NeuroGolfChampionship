#!/usr/bin/env python3
"""Task 198 minimal rebuild: grid-of-cells, color cells 3/4 by gap adjacency.

Rule (verified 266/266 in numpy across train+test+arc-gen):
  The grid color G (= unique most-frequent nonzero color) draws a regular lattice
  of 1-wide gridlines dividing the grid into equal square cells. Some gridline
  segments have a 1-cell GAP (input 0 where G is expected). Output keeps G on
  intact gridline pixels. A cell is colored 4 if it (or any cell reachable through
  gaps) borders a gap; otherwise 3. Gap pixels themselves become 4.
  Equivalently: seed = gap pixels (input!=G AND lying on a gridline row/col);
  flood the seed 4-connected through all non-gridline (passable) pixels, blocked by
  intact gridline walls (a gap is the only place flood can cross a gridline). Every
  passable pixel reached -> 4, every other passable pixel -> 3.

ONNX graph (opset 14, ir_version 8), uint8/bool/fp32 intermediates:
  present = ReduceSum(X, ch) > 0            real-grid mask (pad cells -> 0)
  G       = argmax over per-channel nonzero pixel-counts (color 0 excluded)
  wall    = Gather(X, G, axis=ch)          gridline channel = 1 where line intact
  nonwall = present AND NOT wall            passable cells
  grow/gcol via ReduceSum(wall) >= thr      gridline rows / cols
  gap     = (grow OR gcol) AND nonwall      gridline gaps (flood seed)
  flood   = STEPS x: Mul(MaxPool 1x3|3x1 (alternating), nonwall)  4-conn, wall-blocked
            (single-axis dilate + mask each step so a 1-wide wall can't be jumped)
  is4     = flood ;  is3 = nonwall AND NOT is4
  M(uint8)= G on wall, 3 on is3, 4 on is4, 255 outside grid
  output  = Equal(M, arange(10))           bool one-hot, FREE.
STEPS=12: a >=5-interior block fills from any single border gap in <=10 alternating
steps (verified: 10 suffices for all 266 examples; 12 = safety margin).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task198.onnx"
TASK = 198
STEPS = 12
THR = 8.0


def build():
    init = [
        # channel-0 mask to exclude background from argmax (1,10,1,1)
        numpy_helper.from_array(
            np.array([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1), "ch_nz"),
        numpy_helper.from_array(np.array(THR, np.float32), "thr"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        # color index per channel for argmax->Gscalar and for final Equal one-hot
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "carangef"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "carangeu"),
        numpy_helper.from_array(np.array(3, np.uint8), "u3"),
        numpy_helper.from_array(np.array(4, np.uint8), "u4"),
        numpy_helper.from_array(np.array(255, np.uint8), "sentu"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([1], np.int64), "shp1"),
    ]
    n = []
    # present mask (1,1,30,30): 1 where a real cell exists
    n.append(helper.make_node("ReduceSum", ["input", "ax1"], ["pres_f"],
                              keepdims=1))
    n.append(helper.make_node("Greater", ["pres_f", "zero"], ["pres_b"]))
    # gridline color G = unique most-frequent nonzero color.
    n.append(helper.make_node("ReduceSum", ["input", "ax23"], ["ccnt"],
                              keepdims=1))  # (1,10,1,1)
    n.append(helper.make_node("Mul", ["ccnt", "ch_nz"], ["ccntnz"]))
    n.append(helper.make_node("ReduceMax", ["ccntnz"], ["cmax"],
                              axes=[1], keepdims=1))  # (1,1,1,1)
    n.append(helper.make_node("Equal", ["ccntnz", "cmax"], ["wsel_b"]))  # (1,10,1,1)
    n.append(helper.make_node("Cast", ["wsel_b"], ["wself"], to=TensorProto.FLOAT))
    n.append(helper.make_node("Mul", ["carangef", "wself"], ["gcontrib"]))
    n.append(helper.make_node("ReduceSum", ["gcontrib", "ax1"], ["gscf"],
                              keepdims=1))  # (1,1,1,1) float = G value
    n.append(helper.make_node("Cast", ["gscf"], ["gsc"], to=TensorProto.UINT8))
    # G channel index for Gather: reshape gscf to (1,) int64
    n.append(helper.make_node("Reshape", ["gscf", "shp1"], ["gidx_f"]))
    n.append(helper.make_node("Cast", ["gidx_f"], ["gidx"], to=TensorProto.INT64))
    # wall = the gridline channel directly (pad cells already 0 there) (1,1,30,30)
    n.append(helper.make_node("Gather", ["input", "gidx"], ["wallf"], axis=1))
    n.append(helper.make_node("Greater", ["wallf", "zero"], ["wall_b"]))
    n.append(helper.make_node("Cast", ["wall_b"], ["wallu"], to=TensorProto.UINT8))
    # nonwall (passable real) = present AND NOT wall
    n.append(helper.make_node("Not", ["wall_b"], ["nwall0"]))
    n.append(helper.make_node("And", ["nwall0", "pres_b"], ["npass_b"]))
    n.append(helper.make_node("Cast", ["npass_b"], ["npu"], to=TensorProto.UINT8))
    # gridline rows / cols: count walls per row/col, compare >= thr
    n.append(helper.make_node("ReduceSum", ["wallf", "ax3"], ["rcnt"],
                              keepdims=1))  # (1,1,30,1)
    n.append(helper.make_node("ReduceSum", ["wallf", "ax2"], ["ccnt2"],
                              keepdims=1))  # (1,1,1,30)
    n.append(helper.make_node("GreaterOrEqual", ["rcnt", "thr"], ["grow"]))
    n.append(helper.make_node("GreaterOrEqual", ["ccnt2", "thr"], ["gcol"]))
    n.append(helper.make_node("Or", ["grow", "gcol"], ["onl_b"]))  # (1,1,30,30) bool
    n.append(helper.make_node("And", ["onl_b", "npass_b"], ["gap_b"]))  # seed
    n.append(helper.make_node("Cast", ["gap_b"], ["gap"], to=TensorProto.UINT8))
    # flood: cur starts at gap; blocked by passable (npu) mask. all uint8.
    # Alternate single-axis 1x3 / 3x1 dilations, masking after EACH so a 1-wide
    # wall (and its diagonal corners) can never be jumped. 2 tensors per step.
    cur = "gap"
    for s in range(STEPS):
        p = f"p{s}"; nx = f"cur{s}"
        ks = [1, 3] if s % 2 == 0 else [3, 1]
        pd = [0, 1, 0, 1] if s % 2 == 0 else [1, 0, 1, 0]
        n.append(helper.make_node("MaxPool", [cur], [p],
                                  kernel_shape=ks, pads=pd))
        n.append(helper.make_node("Mul", [p, "npu"], [nx]))
        cur = nx
    # is4 = cur (uint8 0/1) ; is3 = npass AND NOT is4   (uint8 arithmetic)
    n.append(helper.make_node("Sub", ["npu", cur], ["is3u"]))  # uint8 0/1
    # color-index map M (1,1,30,30) uint8: G on wall, 3 on is3, 4 on is4, else 0
    n.append(helper.make_node("Mul", ["wallu", "gsc"], ["mw"]))
    n.append(helper.make_node("Mul", ["is3u", "u3"], ["mthree"]))
    n.append(helper.make_node("Mul", [cur, "u4"], ["mfour"]))
    n.append(helper.make_node("Add", ["mw", "mthree"], ["mm1"]))
    n.append(helper.make_node("Add", ["mm1", "mfour"], ["Mf"]))  # 0 outside grid
    # outside-grid pad cells -> sentinel 255 so no channel fires
    n.append(helper.make_node("Where", ["pres_b", "Mf", "sentu"], ["Mu"]))
    # one-hot: channel c fires iff Mu == c  -> output is FREE
    n.append(helper.make_node("Equal", ["Mu", "carangeu"], ["output"]))

    graph = helper.make_graph(
        n, "t198_gridgap",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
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
