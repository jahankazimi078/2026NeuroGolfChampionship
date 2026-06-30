#!/usr/bin/env python3
"""Task 384 minimal rebuild: crop bbox of color-4 shape, upscale 2x.

Rule (verified 266/266 in numpy): input is always 9x9, colors {0,4}; output is the
bounding box of the single color-4 shape, pixel-upscaled 2x (kron with 2x2 ones).

All color-4 cells lie in rows/cols 0..7, so an 8x8 source region suffices.

Graph (opset 12), 4D throughout, tiny uint8/bool/int32 intermediates (cost 4163):
  ch4   = Slice(input, ch 4, rows 0:8, cols 0:8)          (1,1,8,8) f32
  gb    = Cast(ch4 -> bool); g = Where(gb, 4, 0)          (1,1,8,8) u8  value plane
  row_any = ReduceMax(g, axes 0,1,3); col_any = ReduceMax(g, axes 0,1,2)  (8,) occupancy
  y0 = ArgMax(row_any); x0 = ArgMax(col_any)                     first occupied row/col
  y1 = 7 - ArgMax(reverse(row_any)); x1 likewise                 last occupied row/col
  2h = 2*(y1-y0+1); 2w = 2*(x1-x0+1)                             upscaled bbox size
  rs = clip(y0 + half, 0, 7); cs = clip(x0 + half, 0,7) half[i]=i//2 (upscale+shift, i32)
  shifted = Gather(g, rs, axis=2) then Gather(., cs, axis=3)     (1,1,30,30) u8
  rect = (arange<2h)[..,None] & (arange<2w)[..,None,:]           (1,1,30,30) bool
  M    = Where(rect, shifted, 255)                               (1,1,30,30) u8 label map
  out  = Equal(M, [0..9](1,10,1,1))                              (1,10,30,30) bool (FREE)
Channel 0 fires where M==0 (background inside grid); channel 4 where M==4
(upscaled shape cell); sentinel 255 (outside grid) matches nothing.
Rows/cols beyond y1/x1 are background (max occupied index 7), so clipped Gathers yield 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task384.onnx"
TASK = 384


def build():
    half = (np.arange(30) // 2).astype(np.int32)          # upscale offsets
    init = [
        numpy_helper.from_array(np.array([4, 0, 0], np.int64), "sl_start"),
        numpy_helper.from_array(np.array([5, 8, 8], np.int64), "sl_end"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_axes"),
        numpy_helper.from_array(np.arange(7, -1, -1, np.int64), "rev8"),
        numpy_helper.from_array(np.array(7, np.int64), "seven"),
        numpy_helper.from_array(np.array(1, np.int64), "one"),
        numpy_helper.from_array(np.array(2, np.int64), "two"),
        numpy_helper.from_array(half, "half"),
        numpy_helper.from_array(np.array(0, np.int32), "zero32"),
        numpy_helper.from_array(np.array(7, np.int32), "seven32"),
        numpy_helper.from_array(np.arange(30, dtype=np.int64), "rng30"),
        numpy_helper.from_array(np.array([1, 1, 30, 1], np.int64), "shape_r"),
        numpy_helper.from_array(np.array([1, 1, 1, 30], np.int64), "shape_c"),
        numpy_helper.from_array(np.array(4, np.uint8), "four"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero8"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng10"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sl_start", "sl_end", "sl_axes"],
                         ["ch4"]),                                   # (1,1,9,9)
        helper.make_node("Cast", ["ch4"], ["gb"], to=TensorProto.BOOL),
        helper.make_node("Where", ["gb", "four", "zero8"], ["g"]),  # (1,1,9,9) u8
        # row/col occupancy collapsed to 1D (uint8 0/4)
        helper.make_node("ReduceMax", ["g"], ["row_any"],
                         axes=[0, 1, 3], keepdims=0),  # (9,)
        helper.make_node("ReduceMax", ["g"], ["col_any"],
                         axes=[0, 1, 2], keepdims=0),  # (9,)
        # first occupied
        helper.make_node("ArgMax", ["row_any"], ["y0"], axis=0, keepdims=0),
        helper.make_node("ArgMax", ["col_any"], ["x0"], axis=0, keepdims=0),
        # last occupied via reversed scan
        helper.make_node("Gather", ["row_any", "rev8"], ["row_rev"], axis=0),
        helper.make_node("Gather", ["col_any", "rev8"], ["col_rev"], axis=0),
        helper.make_node("ArgMax", ["row_rev"], ["y1r"], axis=0, keepdims=0),
        helper.make_node("ArgMax", ["col_rev"], ["x1r"], axis=0, keepdims=0),
        helper.make_node("Sub", ["seven", "y1r"], ["y1"]),
        helper.make_node("Sub", ["seven", "x1r"], ["x1"]),
        # upscaled bbox size 2h, 2w
        helper.make_node("Sub", ["y1", "y0"], ["hm1"]),
        helper.make_node("Sub", ["x1", "x0"], ["wm1"]),
        helper.make_node("Add", ["hm1", "one"], ["h"]),
        helper.make_node("Add", ["wm1", "one"], ["w"]),
        helper.make_node("Mul", ["h", "two"], ["h2"]),
        helper.make_node("Mul", ["w", "two"], ["w2"]),
        # source indices rs=clip(y0+half,0,8), cs=clip(x0+half,0,8) in int32
        helper.make_node("Cast", ["y0"], ["y0i"], to=TensorProto.INT32),
        helper.make_node("Cast", ["x0"], ["x0i"], to=TensorProto.INT32),
        helper.make_node("Add", ["y0i", "half"], ["rs_u"]),
        helper.make_node("Add", ["x0i", "half"], ["cs_u"]),
        helper.make_node("Clip", ["rs_u", "zero32", "seven32"], ["rs"]),
        helper.make_node("Clip", ["cs_u", "zero32", "seven32"], ["cs"]),
        # gather rows (axis2) then cols (axis3) -> (1,1,30,30) upscaled+repositioned
        helper.make_node("Gather", ["g", "rs"], ["sh_rows"], axis=2),
        helper.make_node("Gather", ["sh_rows", "cs"], ["shifted"], axis=3),
        # bbox rectangle at origin (1,1,30,30) bool
        helper.make_node("Less", ["rng30", "h2"], ["rin"]),
        helper.make_node("Less", ["rng30", "w2"], ["cin"]),
        helper.make_node("Reshape", ["rin", "shape_r"], ["rin2"]),
        helper.make_node("Reshape", ["cin", "shape_c"], ["cin2"]),
        helper.make_node("And", ["rin2", "cin2"], ["rect"]),
        # label map: inside rect -> shifted (0 or 4), outside -> 255
        helper.make_node("Where", ["rect", "shifted", "sent"], ["M"]),
        helper.make_node("Equal", ["M", "rng10"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t384_crop_up2",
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
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
