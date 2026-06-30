#!/usr/bin/env python3
"""Task 002 minimal rebuild: flood-fill enclosed-background recolor.

Rule (verified 268/268 in numpy across train+test+arc-gen):
  Input cells are 0 (background) or 3 (wall). Output: every wall stays 3;
  every background cell that is 4-connected to the grid border (reachable
  without crossing a wall) stays 0; every background cell that is ENCLOSED
  by walls (not border-reachable) becomes 4.

Implementation: iterative single-cell flood fill from the border over the
free (non-wall) cells. Work on a cropped SxS region (S=20): grids are <=20x20
anchored at top-left, so the 20x20 crop holds the whole grid; rows/cols past
the grid edge are free and connect the grid border to the crop border exactly
as the 30x30 padding does (crop result == full result, verified 268/268).

Per iteration (fp16, keeps reach in {0,1}):
  sum  = Conv(reach, plus-kernel, pads=1)  # self + 4 neighbours, 0..5
  reach= Min(free, sum)                     # clip to free, <=1
Min(free,.) both clips to 1 and masks walls in a single node.
N=28 flood iterations (max observed 21 over 262 arc-gen; 33% margin).

Seed: reach0 = free * border_mask (free cells on the SxS outer frame).
free = 1 - wall; wall = input channel 3 (only colors 0,3,4 occur; input has
only 0 and 3).

Assembly: one SxS uint8 label image (0 open-bg, 3 wall, 4 enclosed-bg, 255
sentinel for out-of-grid), padded to 30x30 with 255, then Equal vs the channel
range 0..9 gives the (1,10,30,30) bool output (FREE). bg = input channel 0
marks only in-grid background, so out-of-grid cells stay 255 -> all channels 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task002.onnx"
TASK = 2
S = 20          # crop size (grids are <=20x20, anchored top-left)
N = 28          # flood iterations (max observed 21 over 262 arc-gen; 33% margin)
F16 = TensorProto.FLOAT16


def f16(arr, name):
    return numpy_helper.from_array(arr.astype(np.float16), name)


def build():
    # plus-shaped conv kernel (1,1,3,3): center + 4 orthogonal neighbours
    plus = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.float16).reshape(1, 1, 3, 3)
    # border mask SxS: 1 on outer frame, 0 inside
    border = np.zeros((1, 1, S, S), np.float16)
    border[..., 0, :] = 1
    border[..., -1, :] = 1
    border[..., :, 0] = 1
    border[..., :, -1] = 1
    # channel selector weights for a 1x1 conv on the (1,10,30,30) float input
    w_ch3 = np.zeros((1, 10, 1, 1), np.float32); w_ch3[0, 3] = 1
    w_ch0 = np.zeros((1, 10, 1, 1), np.float32); w_ch0[0, 0] = 1
    one = np.array(1, np.float16)

    init = [
        f16(plus, "plus"),
        numpy_helper.from_array(border, "border"),
        numpy_helper.from_array(w_ch3, "w_ch3"),
        numpy_helper.from_array(w_ch0, "w_ch0"),
        numpy_helper.from_array(one, "one"),
    ]

    nodes = []
    # ch3 (wall) and ch0 (background) over full 30x30, fp16
    nodes.append(helper.make_node("Conv", ["input", "w_ch3"], ["wall30"]))
    nodes.append(helper.make_node("Conv", ["input", "w_ch0"], ["bg30"]))
    # crop wall to SxS: rows 0:S, cols 0:S
    nodes.append(helper.make_node(
        "Slice", ["wall30", "crop_starts", "crop_ends", "crop_axes"],
        ["wallS32"]))
    nodes.append(helper.make_node("Cast", ["wallS32"], ["wallS"], to=F16))
    # free = 1 - wallS
    nodes.append(helper.make_node("Sub", ["one", "wallS"], ["free"]))
    # seed reach = free * border
    nodes.append(helper.make_node("Mul", ["free", "border"], ["reach0"]))

    prev = "reach0"
    for i in range(N):
        cn = f"c{i}"
        rn = f"r{i}"
        nodes.append(helper.make_node("Conv", [prev, "plus"], [cn],
                                      pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Min", ["free", cn], [rn]))
        prev = rn
    reach = prev

    # crop bg to SxS
    nodes.append(helper.make_node(
        "Slice", ["bg30", "crop_starts", "crop_ends", "crop_axes"], ["bgS32"]))
    nodes.append(helper.make_node("Cast", ["bgS32"], ["bgS"], to=F16))

    # Build a single SxS label image (fp16) then Equal against channel range.
    # label = 255 + bg*(4 - 4*reach - 255) + wall*(3 - 255)
    #   outside grid (bg=wall=0)      -> 255 (sentinel, matches no channel)
    #   wall (wall=1)                 -> 3
    #   open bg (bg=1, reach=1)       -> 0
    #   enclosed bg (bg=1, reach=0)   -> 4
    nodes.append(helper.make_node("Mul", ["bgS", reach], ["bgr"]))      # bg*reach
    # bg_term = 4*bg - 4*bg*reach - 255*bg = -251*bg - 4*bgr
    nodes.append(helper.make_node("Mul", ["bgS", "c_n251"], ["t1"]))    # -251*bg
    nodes.append(helper.make_node("Mul", ["bgr", "c_n4"], ["t2"]))      # -4*bgr
    nodes.append(helper.make_node("Mul", ["wallS", "c_n252"], ["t3"]))  # -252*wall
    nodes.append(helper.make_node("Sum", ["c255", "t1", "t2", "t3"], ["labf"]))
    nodes.append(helper.make_node("Cast", ["labf"], ["labu"], to=TensorProto.UINT8))
    # pad SxS -> 30x30 with sentinel 255
    nodes.append(helper.make_node("Pad", ["labu", "sp_pads", "sent255"], ["lab30"]))
    # output channel c fires iff lab30 == c  (c in 0..9); sentinel 255 matches none
    nodes.append(helper.make_node("Equal", ["lab30", "chrange"], ["output"]))

    init += [
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "crop_starts"),
        numpy_helper.from_array(np.array([1, 1, S, S], np.int64), "crop_ends"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "crop_axes"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - S, 30 - S], np.int64), "sp_pads"),
        f16(np.array(255, np.float16), "c255"),
        f16(np.array(-251, np.float16), "c_n251"),
        f16(np.array(-4, np.float16), "c_n4"),
        f16(np.array(-252, np.float16), "c_n252"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent255"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "chrange"),
    ]

    graph = helper.make_graph(
        nodes, "t002_floodfill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
