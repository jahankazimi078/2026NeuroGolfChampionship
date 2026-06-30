#!/usr/bin/env python3
"""Task 181 minimal rebuild: mirror-copy the 8-shape in the arrow direction.

Rule (verified 266/266 in numpy): grids are 6x9, colors {0,4,8}. The 8-shape sits
in the top 3x3 block at rows0-2 cols3-5. A 4 "arrow" sits at rows3-5 cols3-5; its
top corner cell points left (corner (3,3)) or right (corner (3,5)). The output
keeps everything and adds a LEFT-RIGHT mirrored copy of the 8-block into the
adjacent 3x3 block: cols0-2 if the arrow points left, cols6-8 if right.

A single width-Gather of the 3x3 eight-patch yields [left-mirror | original |
right-mirror] across the 9 top columns at once. A keep mask (original always on;
left/right side enabled by the arrow gate) selects which copies survive. Build a
single-channel uint8 scalar 6x9 grid, one-hot via Equal vs (1,10,1,1) colour
range, then Pad (bool, opset 13) to the 30x30 output (FREE).

  patchf = input[:,8:9,0:3,3:6]                              (1,1,3,3) f32
  patch  = Greater(patchf,0)                                 (1,1,3,3) bool
  full9  = Gather(patch,[2,1,0,0,1,2,2,1,0],axis=3)          (1,1,3,9) bool  L|orig|R
  dl     = Greater(input[:,4:5,3:4,3:4],0)                   (1,1,1,1) bool  arrow-left
  dr     = Greater(input[:,4:5,3:4,5:6],0)                   (1,1,1,1) bool  arrow-right
  keepLR = (dl & maskL) | (dr & maskR)                       (1,1,3,9) bool  (maskM merged: maskL/R have True in middle too)
  topm   = full9 & keep                                      (1,1,3,9) bool  eight cells
  bot4   = Greater(input[:,4:5,3:6,0:9],0)                   (1,1,3,9) bool  four cells rows3-5
  tS     = Where(topm,8,0); bS = Where(bot4,4,0)             (1,1,3,9) uint8
  S      = Concat(tS,bS,axis=2)                              (1,1,6,9) uint8 scalar grid
  oneh   = Equal(S,range10)                                  (1,10,6,9) bool
  output = Pad(oneh -> 30x30, False)                         (1,10,30,30) bool (FREE)
keep = maskL(cols0-5)|... ensures middle (original, cols3-5) is ALWAYS kept while
the left (cols0-2) / right (cols6-8) mirror survives only when its gate fires.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task181.onnx"
TASK = 181


def build():
    range10 = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)
    # maskL: keep cols0-5 when arrow-left (original middle 3-5 + left mirror 0-2)
    maskL = np.zeros((1, 1, 3, 9), bool); maskL[..., 0:6] = True
    # maskR: keep cols3-8 when arrow-right (original middle 3-5 + right mirror 6-8)
    maskR = np.zeros((1, 1, 3, 9), bool); maskR[..., 3:9] = True
    init = [
        numpy_helper.from_array(np.array(0.0, np.float32), "zf"),
        numpy_helper.from_array(np.array([2, 1, 0, 0, 1, 2, 2, 1, 0], np.int64), "midx"),
        numpy_helper.from_array(maskL, "maskL"),
        numpy_helper.from_array(maskR, "maskR"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(4, np.uint8), "c4"),
        numpy_helper.from_array(np.array(0, np.uint8), "c0"),
        numpy_helper.from_array(range10, "range10"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 24, 21], np.int64), "pad30"),
        numpy_helper.from_array(np.array(False), "fb"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array([8, 0, 3], np.int64), "p_s"),
        numpy_helper.from_array(np.array([9, 3, 6], np.int64), "p_e"),
        numpy_helper.from_array(np.array([4, 3, 3], np.int64), "dl_s"),
        numpy_helper.from_array(np.array([5, 4, 4], np.int64), "dl_e"),
        numpy_helper.from_array(np.array([4, 3, 5], np.int64), "dr_s"),
        numpy_helper.from_array(np.array([5, 4, 6], np.int64), "dr_e"),
        numpy_helper.from_array(np.array([4, 3, 3], np.int64), "b4_s"),
        numpy_helper.from_array(np.array([5, 6, 6], np.int64), "b4_e"),
        numpy_helper.from_array(np.array([0, 0, 0, 3, 0, 0, 0, 3], np.int64), "padb"),
    ]

    nodes = [
        helper.make_node("Slice", ["input", "p_s", "p_e", "ax"], ["patchf"]),
        helper.make_node("Greater", ["patchf", "zf"], ["patch"]),
        helper.make_node("Gather", ["patch", "midx"], ["full9"], axis=3),
        helper.make_node("Slice", ["input", "dl_s", "dl_e", "ax"], ["dlf"]),
        helper.make_node("Greater", ["dlf", "zf"], ["dl"]),
        helper.make_node("Slice", ["input", "dr_s", "dr_e", "ax"], ["drf"]),
        helper.make_node("Greater", ["drf", "zf"], ["dr"]),
        helper.make_node("And", ["dl", "maskL"], ["gl"]),
        helper.make_node("And", ["dr", "maskR"], ["gr"]),
        helper.make_node("Or", ["gl", "gr"], ["keep"]),
        helper.make_node("And", ["full9", "keep"], ["topm"]),
        helper.make_node("Slice", ["input", "b4_s", "b4_e", "ax"], ["b4f"]),
        helper.make_node("Greater", ["b4f", "zf"], ["bot4"]),
        helper.make_node("Where", ["topm", "c8", "c0"], ["tS"]),
        helper.make_node("Where", ["bot4", "c4", "c0"], ["bS3"]),
        helper.make_node("Pad", ["bS3", "padb", "c0"], ["bS"]),
        helper.make_node("Concat", ["tS", "bS"], ["S"], axis=2),
        helper.make_node("Equal", ["S", "range10"], ["oneh"]),
        helper.make_node("Pad", ["oneh", "pad30", "fb"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t181_mirror",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
