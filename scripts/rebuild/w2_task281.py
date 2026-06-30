#!/usr/bin/env python3
"""Task 281 minimal rebuild: stretch a bordered rectangle to reach the marker.

Rule (verified 266/266 in numpy): the input holds one bordered rectangle (border
color = the higher-count of the two rectangle colors, inner color = the lower) and
one lone marker pixel (color 8, count 1) that lies strictly outside the rectangle
bbox in exactly one axis. The output is the bounding box of ALL nonzero cells
(rectangle UNION marker), redrawn with the same border outline and inner fill.

Graph idea (opset 12): the new bbox is exactly bbox(all nonzero). Compute the
nonzero-presence map, take row/col "has-nonzero" profiles, run forward+reverse
CumSum to get, per axis, m = min(fwd, rev): m>=1 marks the band, m>=2 marks the
band interior (edges have m==1). Outer-product the row/col band/interior masks to
get the 2D inside / interior masks; the border is inside-minus-interior. Build a
uint8 color map M: padding -> 255 (sentinel), in-grid background -> 0, whole bbox
-> border color, then interior overwritten with inner color. Border/inner color
SCALARS come from the per-channel counts (exclude ch0 + ch8): border one-hot =
argmax, inner one-hot = the other present color; dot with [0..9] -> the value.
Final Equal(M, [0..9]) -> (1,10,30,30) bool output (output tensor is FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task281.onnx"
TASK = 281


def build():
    init = [
        # slice channel 0 (background plane)
        numpy_helper.from_array(np.array([0], np.int64), "c0s"),
        numpy_helper.from_array(np.array([1], np.int64), "c0e"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        # color-index vector and channel mask (zero out ch0 and ch8)
        numpy_helper.from_array(np.arange(10, dtype=np.float32), "idx"),
        numpy_helper.from_array(
            np.array([0, 1, 1, 1, 1, 1, 1, 1, 0, 1], np.float32), "keep"),
        # thresholds
        numpy_helper.from_array(np.array(0.0, np.float32), "z"),
        # interior threshold (neighbor count == 3) and 1-D conv kernels
        numpy_helper.from_array(np.array(2.5, np.float32), "t25"),
        numpy_helper.from_array(np.ones((1, 1, 3, 1), np.float32), "kr"),
        numpy_helper.from_array(np.ones((1, 1, 1, 3), np.float32), "kc"),
        # sentinel / background color map values (uint8)
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.array(0, np.uint8), "bg0"),
        # output range [0..9] over the channel axis
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # presence (1 inside grid) and nonzero-presence maps
        # row / col nonzero-count profiles computed WITHOUT a full (1,1,30,30) nz:
        # per-row/col per-channel sums, then total minus background (ch0) counts.
        helper.make_node("ReduceSum", ["input"], ["rsum"],
                         axes=[3], keepdims=1),                  # (1,10,30,1)
        helper.make_node("ReduceSum", ["rsum"], ["rtot"],
                         axes=[1], keepdims=1),                  # (1,1,30,1)
        helper.make_node("Slice", ["rsum", "c0s", "c0e", "ax1"], ["rbg"]),
        helper.make_node("Sub", ["rtot", "rbg"], ["rowhas"]),    # (1,1,30,1)
        helper.make_node("ReduceSum", ["input"], ["csum"],
                         axes=[2], keepdims=1),                  # (1,10,1,30)
        helper.make_node("ReduceSum", ["csum"], ["ctot"],
                         axes=[1], keepdims=1),                  # (1,1,1,30)
        helper.make_node("Slice", ["csum", "c0s", "c0e", "ax1"], ["cbg"]),
        helper.make_node("Sub", ["ctot", "cbg"], ["colhas"]),    # (1,1,1,30)
        # forward + reverse cumsum -> per-axis min m (m>=1 marks the band).
        # The band is the contiguous fill between first/last nonzero in the axis.
        helper.make_node("CumSum", ["rowhas", "ax1c"], ["rf"]),
        helper.make_node("CumSum", ["rowhas", "ax1c"], ["rr"], reverse=1),
        helper.make_node("Min", ["rf", "rr"], ["mr"]),           # (1,1,30,1)
        helper.make_node("CumSum", ["colhas", "ax1c2"], ["cf"]),
        helper.make_node("CumSum", ["colhas", "ax1c2"], ["cr"], reverse=1),
        helper.make_node("Min", ["cf", "cr"], ["mc"]),           # (1,1,1,30)
        # band float masks (0/1); marker may leave a sparse axis so interior must
        # be derived by POSITION (neighbor count) not by the cumsum magnitude.
        helper.make_node("Greater", ["mr", "z"], ["rbb"]),       # (1,1,30,1) bool
        helper.make_node("Greater", ["mc", "z"], ["cbb"]),       # (1,1,1,30) bool
        helper.make_node("And", ["rbb", "cbb"], ["inside"]),     # (1,1,30,30)
        helper.make_node("Cast", ["rbb"], ["rbf"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["cbb"], ["cbf"], to=TensorProto.FLOAT),
        # 1-D neighbor sum via Conv (kernel of ones, pad 1); ==3 -> band interior
        helper.make_node("Conv", ["rbf", "kr"], ["rcnt"], pads=[1, 0, 1, 0]),
        helper.make_node("Conv", ["cbf", "kc"], ["ccnt"], pads=[0, 1, 0, 1]),
        helper.make_node("Greater", ["rcnt", "t25"], ["ri"]),    # (1,1,30,1)
        helper.make_node("Greater", ["ccnt", "t25"], ["ci"]),    # (1,1,1,30)
        helper.make_node("And", ["ri", "ci"], ["interior"]),     # (1,1,30,30)
        # border / inner color scalars from per-channel counts
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[2, 3], keepdims=0),               # (1,10)
        helper.make_node("Mul", ["cnt", "keep"], ["cntk"]),      # drop ch0,ch8
        helper.make_node("ReduceMax", ["cntk"], ["mx"],
                         axes=[1], keepdims=1),                  # (1,1)
        helper.make_node("GreaterOrEqual", ["cntk", "mx"], ["bvec"]),  # border 1h
        helper.make_node("Greater", ["cntk", "z"], ["pres"]),    # present colors
        helper.make_node("Less", ["cntk", "mx"], ["below"]),     # not the max
        helper.make_node("And", ["pres", "below"], ["ivec"]),    # inner one-hot
        helper.make_node("Cast", ["bvec"], ["bvf"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["ivec"], ["ivf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["bvf", "idx"], ["bvi"]),
        helper.make_node("Mul", ["ivf", "idx"], ["ivi"]),
        helper.make_node("ReduceSum", ["bvi"], ["bcolf"],
                         axes=[1], keepdims=0),                  # (1,)
        helper.make_node("ReduceSum", ["ivi"], ["icolf"],
                         axes=[1], keepdims=0),                  # (1,)
        helper.make_node("Cast", ["bcolf"], ["bcol"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["icolf"], ["icol"], to=TensorProto.UINT8),
        # in-grid mask = outer(row-in-grid, col-in-grid); a row/col is in-grid iff
        # it holds any cell (total count > 0), avoiding a full (1,1,30,30) present.
        helper.make_node("Greater", ["rtot", "z"], ["rin"]),     # (1,1,30,1)
        helper.make_node("Greater", ["ctot", "z"], ["cin"]),     # (1,1,1,30)
        helper.make_node("And", ["rin", "cin"], ["presb"]),      # (1,1,30,30)
        # assemble color map M (uint8): sentinel -> bg -> border -> interior
        helper.make_node("Where", ["presb", "bg0", "sent"], ["M0"]),
        helper.make_node("Where", ["inside", "bcol", "M0"], ["M1"]),
        helper.make_node("Where", ["interior", "icol", "M1"], ["M"]),
        # output (FREE): channel k fires where M == k
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    # cumsum axis scalars (int64) as initializers
    init.append(numpy_helper.from_array(np.array(2, np.int64), "ax1c"))
    init.append(numpy_helper.from_array(np.array(3, np.int64), "ax1c2"))

    graph = helper.make_graph(
        nodes, "t281_stretch_fill",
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
          f"cost={cost} points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
