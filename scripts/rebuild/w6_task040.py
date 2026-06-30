#!/usr/bin/env python3
"""Task 040 minimal rebuild: recolor interior markers to nearest border color.

Rule (verified 266/266 in numpy on train+test+arc-gen): every 10x10 grid has two
solid borders, either VERTICAL (col0 = color A, col9 = color B) or HORIZONTAL
(row0 = color A, row9 = color B). Interior cells of color 3 ("markers") are
recolored to the color of the NEARER border: vertical -> left color if col<=4 else
right color; horizontal -> top color if row<=4 else bottom color. All other cells
unchanged. (Split point 5 because grids are always 10x10.)

Orientation gate: number of nonzero (colored) cells in col0 over rows 0..9.
Vertical => 10 (solid left border); horizontal => <=5. So vert = (count >= 6).

Memory trick: all per-cell logic runs on the 10x10 active region (tiny uint8
tensors), then Pad to 30x30 with a sentinel; the one-hot expansion via the final
Equal produces the FREE output tensor. The only fp32 (1,1,30,30) tensor is the
channel-collapsing Conv color map.
  colidx = Conv(input, krange)         (1,1,30,30) f32  color index per cell
  cs     = Cast(Slice colidx 10x10, uint8)  (1,1,10,10)
  M      = Equal(cs, 3)
  leftcol/rightcol = Slice(cs col0/col9)    (1,1,10,1)
  topcol/botcol     = Slice(cs row0/row9)   (1,1,1,10)
  vpaint = Where(left_half, leftcol, rightcol)
  hpaint = Where(top_half,  topcol,  botcol)
  vert   = ReduceSum(Cast(leftcol>0)) >= 6
  paint  = Where(vert, vpaint, hpaint)
  Cmap   = Where(M, paint, cs)         (1,1,10,10)
  Cpad   = Pad(Cmap, [..0,0,20,20], 200)  (1,1,30,30) uint8  pad sentinel
  output = Equal(Cpad, range10[1,10,1,1]) bool  (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task040.onnx"
TASK = 40


def build():
    krange = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    left_half = np.zeros((1, 1, 1, 10), bool); left_half[..., 0:5] = True
    top_half = np.zeros((1, 1, 10, 1), bool); top_half[:, :, 0:5] = True
    range10 = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(krange, "krange"),
        numpy_helper.from_array(left_half, "left_half"),
        numpy_helper.from_array(top_half, "top_half"),
        numpy_helper.from_array(range10, "range10"),
        numpy_helper.from_array(np.array(3, np.uint8), "three"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(6.0, np.float32), "six"),
        numpy_helper.from_array(np.array(200, np.uint8), "sent"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([1, 1, 10, 10], np.int64), "en"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "axfull"),
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([9], np.int64), "i9"),
        numpy_helper.from_array(np.array([10], np.int64), "i10"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "krange"], ["colidx"]),
        helper.make_node("Slice", ["colidx", "st", "en", "axfull"], ["cf"]),
        helper.make_node("Cast", ["cf"], ["cs"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["cs", "three"], ["M"]),
        helper.make_node("Slice", ["cs", "i0", "i1", "ax3"], ["leftcol"]),
        helper.make_node("Slice", ["cs", "i9", "i10", "ax3"], ["rightcol"]),
        helper.make_node("Slice", ["cs", "i0", "i1", "ax2"], ["topcol"]),
        helper.make_node("Slice", ["cs", "i9", "i10", "ax2"], ["botcol"]),
        helper.make_node("Where", ["left_half", "leftcol", "rightcol"], ["vpaint"]),
        helper.make_node("Where", ["top_half", "topcol", "botcol"], ["hpaint"]),
        helper.make_node("Greater", ["leftcol", "u0"], ["nzmask"]),
        helper.make_node("Cast", ["nzmask"], ["nzf"], to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", ["nzf"], ["nzsum"], axes=[2], keepdims=1),
        helper.make_node("GreaterOrEqual", ["nzsum", "six"], ["vert"]),
        helper.make_node("Where", ["vert", "vpaint", "hpaint"], ["paint"]),
        helper.make_node("Where", ["M", "paint", "cs"], ["Cmap"]),
        helper.make_node("Pad", ["Cmap", "pads", "sent"], ["Cpad"]),
        helper.make_node("Equal", ["Cpad", "range10"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t040_border_recolor",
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
