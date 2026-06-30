#!/usr/bin/env python3
"""Task 206 minimal rebuild: copy 3x3 object onto the lone 5, erase the 5.

Rule (verified 266/266 in numpy): the input has one multicolored object whose
nonzero/non-5 cells fit a 3x3 bbox, plus exactly one cell of color 5. The output
keeps the original object, draws a SECOND copy of it translated so the object's
bbox center lands on the 5's cell, and erases the 5. The copy never overlaps the
original and never leaves the grid.

All content lies in the top-left 12x12 (grids are <=12x12). We crop the one-hot
input to (1,10,12,12) and collapse it to a single-channel integer COLOR MAP
(object color per cell, 0 at background and at the 5). We translate that color
map by Gather along H/W (shift dy,dx so the bbox center reaches the 5), overlay
the shifted copy onto the original (Max, since they never overlap), then expand
back to a 10-channel one-hot with a single Equal against arange(10). Cells
outside the real grid are set to sentinel -1 so they match no channel (output
stays all-false there). Pad to 30x30 into the FREE bool output tensor.

dy = fy-(ymin+1), dx = fx-(xmin+1) where (ymin,xmin)=object bbox top-left and
(fy,fx)=the 5. Output bool: harness thresholds >0, so the output tensor is free.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task206.onnx"
TASK = 206
S = 12  # crop size; all grids <= 12x12


def build():
    colmask = np.array([0, 1, 2, 3, 4, 0, 6, 7, 8, 9],
                       np.float32).reshape(1, 10, 1, 1)
    yg = (np.arange(S, dtype=np.float32).reshape(1, 1, S, 1)
          * np.ones((1, 1, 1, S), np.float32))                # (1,1,S,S)
    xg = (np.ones((1, 1, S, 1), np.float32)
          * np.arange(S, dtype=np.float32).reshape(1, 1, 1, S))  # (1,1,S,S)
    arange10 = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "cstart"),
        numpy_helper.from_array(np.array([1, 10, S, S], np.int64), "cend"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "caxes"),
        numpy_helper.from_array(np.array([0, 5, 0, 0], np.int64), "c5s"),
        numpy_helper.from_array(np.array([1, 6, S, S], np.int64), "c5e"),
        numpy_helper.from_array(colmask.reshape(1, 10, 1, 1), "colker"),
        numpy_helper.from_array(arange10, "arange10"),
        numpy_helper.from_array(yg, "yg"),
        numpy_helper.from_array(xg, "xg"),
        numpy_helper.from_array(np.array(99.0, np.float32), "big"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(-1.0, np.float32), "neg1"),
        numpy_helper.from_array(np.arange(S, dtype=np.float32), "ar"),  # (S,)
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(float(S - 1), np.float32), "smax"),
        numpy_helper.from_array(np.array([S, 1], np.int64), "rsh"),
        numpy_helper.from_array(np.array([1, 1, S, S], np.int64), "vsh"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "axall"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - S, 30 - S], np.int64), "pads"),
        numpy_helper.from_array(np.array(False), "falze"),
    ]

    nodes = [
        # crop input -> (1,10,12,12) float
        helper.make_node("Slice", ["input", "cstart", "cend", "caxes"],
                         ["crop"]),
        # color map (1,1,S,S): object color per cell, 0 at bg / 5
        # 1x1 Conv with kernel = color weights collapses 10 channels -> 1
        helper.make_node("Conv", ["crop", "colker"], ["cmap"]),
        # in-grid indicator (1,1,S,S)
        helper.make_node("ReduceMax", ["crop"], ["presm"],
                         axes=[1], keepdims=1),
        helper.make_node("Greater", ["presm", "zero"], ["pres_b"]),
        # five channel (1,1,S,S) for its position
        helper.make_node("Slice", ["crop", "c5s", "c5e", "caxes"], ["five"]),
        helper.make_node("Mul", ["five", "yg"], ["fyg"]),
        helper.make_node("ReduceSum", ["fyg", "axall"], ["fy"], keepdims=0),
        helper.make_node("Mul", ["five", "xg"], ["fxg"]),
        helper.make_node("ReduceSum", ["fxg", "axall"], ["fx"], keepdims=0),
        # object bbox top-left via cmap>0
        helper.make_node("Greater", ["cmap", "zero"], ["obj_b"]),
        helper.make_node("Where", ["obj_b", "yg", "big"], ["ywh"]),
        helper.make_node("ReduceMin", ["ywh"], ["ymin"], keepdims=0),
        helper.make_node("Where", ["obj_b", "xg", "big"], ["xwh"]),
        helper.make_node("ReduceMin", ["xwh"], ["xmin"], keepdims=0),
        # dy, dx
        helper.make_node("Add", ["ymin", "one"], ["cy"]),
        helper.make_node("Sub", ["fy", "cy"], ["dy"]),
        helper.make_node("Add", ["xmin", "one"], ["cx"]),
        helper.make_node("Sub", ["fx", "cx"], ["dx"]),
        # source indices ar-d + validity (source stayed in [0,S-1])
        helper.make_node("Sub", ["ar", "dy"], ["ridx_f"]),
        helper.make_node("Sub", ["ar", "dx"], ["cidx_f"]),
        helper.make_node("Clip", ["ridx_f", "zero", "smax"], ["ridx_c"]),
        helper.make_node("Clip", ["cidx_f", "zero", "smax"], ["cidx_c"]),
        helper.make_node("Equal", ["ridx_f", "ridx_c"], ["rvalid"]),  # (S,)
        helper.make_node("Equal", ["cidx_f", "cidx_c"], ["cvalid"]),  # (S,)
        helper.make_node("Cast", ["ridx_c"], ["ridx"], to=TensorProto.INT64),
        helper.make_node("Cast", ["cidx_c"], ["cidx"], to=TensorProto.INT64),
        # vmask (1,1,S,S) = rvalid(S,1) AND cvalid(1,S)
        helper.make_node("Reshape", ["rvalid", "rsh"], ["rvc"]),
        helper.make_node("And", ["rvc", "cvalid"], ["vmask2"]),
        helper.make_node("Reshape", ["vmask2", "vsh"], ["vmask"]),
        # shift color map: Gather along H then W, mask by validity
        helper.make_node("Gather", ["cmap", "ridx"], ["g1"], axis=2),
        helper.make_node("Gather", ["g1", "cidx"], ["g2"], axis=3),
        helper.make_node("Where", ["vmask", "g2", "zero"], ["copyc"]),
        # overlay original + shifted copy (non-overlapping) -> result color map
        helper.make_node("Max", ["cmap", "copyc"], ["resc"]),
        # outside-grid -> sentinel -1 so it matches no channel
        helper.make_node("Where", ["pres_b", "resc", "neg1"], ["res"]),
        # expand to 10-channel one-hot via Equal against arange(10)
        helper.make_node("Equal", ["res", "arange10"], ["out12"]),  # bool
        # pad bool back to 30x30 -> FREE output
        helper.make_node("Pad", ["out12", "pads", "falze"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t206_copy_onto_5",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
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
