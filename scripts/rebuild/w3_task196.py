#!/usr/bin/env python3
"""Task 196 minimal rebuild: recolor enclosing objects' inner ring to 3.

Rule (verified 266/266 in numpy): input is binary {0,1}; grids 9/12/15 anchored
top-left. Flood-fill the background (color 0) from the grid border with 8-connectivity;
background cells NOT reached are "holes" (enclosed regions). Every color-1 cell that is
8-adjacent to a hole is recolored 3. All other cells unchanged.

Implementation (all work on the top-left 15x15 crop; grids <=15 so this is lossless,
and pad cells are background which is border-reachable so they never create false holes):
  m1   = Slice input ch1 -> (1,1,15,15) fp32          color-1 indicator
  m0   = Slice input ch0 -> (1,1,15,15) fp32          color-0 indicator (in-grid only)
  bg   = 1 - m1   (fp16)   background within crop (pad cells -> 1, correct)
  seed = bg * BORDER       BORDER = 1 on the 15x15 frame, 0 inside (225-elem const)
  reach = geodesic dilation: N x [ reach = MaxPool3x3(reach) * bg ]  (8-conn flood)
  holes = bg * (1 - reach)                            enclosed background
  hd    = MaxPool3x3(holes)                           dilate holes (8-adjacency)
  ring  = m1 * hd                                     color-1 cells touching a hole
  base  = m1 + 2*ring   -> 0 / 1 / 3   (uint8)        in-grid color index
  pres  = m0 + m1       -> 1 in-grid, 0 in pad
  M     = Where(pres>0, base, SENT=100)               sentinel outside the grid
  Mp    = Pad(M, ...,  value=SENT) -> (1,1,30,30) uint8
  out   = Equal(Mp, RNG)                              RNG=(1,10,1,1) channel->value map
RNG maps channel 0->0, 1->1, 3->3, all others->200 (never match); SENT=100 matches
nothing, so pad cells fire no channel. Output bool (1,10,30,30) is FREE.

MaxPool requires a float dtype in ORT (no uint8/int8 kernel) so the flood runs in fp16;
Where/Equal run in uint8 (ORT has no int8 Where/Equal kernel).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task196.onnx"
TASK = 196
N = 15            # crop size (covers grids up to 15x15)
ITERS = 12        # geodesic flood iterations (observed max needed = 10; +2 margin)
SENT = 100        # pad sentinel (matches no channel)


def build():
    border = np.zeros((1, 1, N, N), np.float16)
    border[0, 0, 0, :] = 1
    border[0, 0, -1, :] = 1
    border[0, 0, :, 0] = 1
    border[0, 0, :, -1] = 1

    rng = np.full((1, 10, 1, 1), 200, np.float16)
    rng[0, 0, 0, 0] = 0
    rng[0, 1, 0, 0] = 1
    rng[0, 3, 0, 0] = 3

    init = [
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "st1"),
        numpy_helper.from_array(np.array([2, N, N], np.int64), "en1"),
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "st0"),
        numpy_helper.from_array(np.array([1, N, N], np.int64), "en0"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array(1, np.float16), "one"),
        numpy_helper.from_array(border, "border"),
        numpy_helper.from_array(np.array(2, np.float16), "two"),
        numpy_helper.from_array(np.array(0, np.float16), "zero"),
        numpy_helper.from_array(np.array(SENT, np.float16), "sent"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N],
                                         np.int64), "pads"),
        numpy_helper.from_array(rng, "rng"),
    ]

    nodes = [
        # color indicators on the 15x15 crop
        helper.make_node("Slice", ["input", "st1", "en1", "ax"], ["m1f"]),
        helper.make_node("Slice", ["input", "st0", "en0", "ax"], ["m0f"]),
        helper.make_node("Cast", ["m1f"], ["m1h"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["m0f"], ["m0h"], to=TensorProto.FLOAT16),
        helper.make_node("Sub", ["one", "m1h"], ["bg"]),
        helper.make_node("Mul", ["bg", "border"], ["reach0"]),
    ]
    # geodesic 8-connected flood: reach = MaxPool3x3(reach) * bg
    cur = "reach0"
    for i in range(ITERS):
        d = f"d{i}"
        r = f"reach{i + 1}"
        nodes.append(helper.make_node("MaxPool", [cur], [d],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Mul", [d, "bg"], [r]))
        cur = r
    reach = cur

    nodes += [
        # holes = bg AND NOT reach  ;  ring dilation of holes (8-adjacency)
        helper.make_node("Sub", ["bg", reach], ["holes"]),
        helper.make_node("MaxPool", ["holes"], ["hd"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Mul", ["m1h", "hd"], ["ringh"]),
        # color-index map: base = m1 + 2*ring (0/1/3); pres = m0 + m1 (in-grid)
        helper.make_node("Mul", ["ringh", "two"], ["ring2"]),
        helper.make_node("Add", ["m1h", "ring2"], ["base"]),
        helper.make_node("Add", ["m0h", "m1h"], ["pres"]),
        helper.make_node("Greater", ["pres", "zero"], ["presb"]),
        helper.make_node("Where", ["presb", "base", "sent"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t196_enclose_ring",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
