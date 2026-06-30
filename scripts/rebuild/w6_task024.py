#!/usr/bin/env python3
"""Task 024 minimal rebuild: cross-projection of colored markers.

Rule (verified 266/266 in numpy over train+test+arc-gen):
  Each nonzero marker projects a full line across the grid.
  - color 1 marker  -> fills its entire ROW with 1
  - color 3 marker  -> fills its entire ROW with 3
  - color 2 marker  -> fills its entire COLUMN with 2
  At a row/column intersection the ROW color wins (rows drawn over columns).
  (Verified: a row never holds both a 1 and a 3.)
  Inside-grid non-line cells stay background (channel 0); pad cells fire nothing.

Per-line color *presence* (robust to any marker count -> Clip to {0,1}) comes
from width/height-spanning Convs whose outputs are tiny.  All arithmetic is on
1-D per-row / per-col tensors; only TWO big (1,1,30,30) uint8 intermediates,
built by broadcasting Where with 1-D conditions.
  rc  = Clip(Conv(input, Wrow[ch1->out0, ch3->out1]), 0, 1)  (1,2,30,1) presence
  r1p = rc[:,0:1] ; r3p = rc[:,1:2] ; rowval = r1p + 3*r3p     (1,1,30,1) 0/1/3
  c2  = Clip(Conv(input, Wcol[ch2]), 0, 1)                     (1,1,1,30) presence
  rowpres = ReduceMax(input,[1,3]) ; colpres = ReduceMax(input,[1,2])  (presence)
  rowcolor=rowval>0 ; transp = rowpres & ~rowcolor ; colsel = c2?2:0
  rowsel = Where(rowcolor, rowval, 200)                        (1,1,30,1)
  Lf  = Where(transp, colsel, rowsel)        (1,1,30,30) uint8  [BIG]
  Lf2 = Where(colpres_b, Lf, 200)            (1,1,30,30) uint8  [BIG]
  output = Equal(Lf2, [0,1,2,3,9,9,9,9,9,9]) (1,10,30,30) bool  (FREE)
ch0 fires inside-grid background (Lf2==0); ch1/ch2/ch3 fire line cells; pad
rows/cols and channels 4-9 match nothing (sentinel 200 / value 9).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task024.onnx"
TASK = 24


def build():
    wrow = np.zeros((2, 10, 1, 30), np.float32)
    wrow[0, 1, 0, :] = 1.0   # out0 = count of color-1 in the row
    wrow[1, 3, 0, :] = 1.0   # out1 = count of color-3 in the row
    wcol = np.zeros((1, 10, 30, 1), np.float32)
    wcol[0, 2, :, 0] = 1.0   # out0 = count of color-2 in the column
    init = [
        numpy_helper.from_array(wrow, "Wrow"),
        numpy_helper.from_array(wcol, "Wcol"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([0], np.int64), "z0"),
        numpy_helper.from_array(np.array(1, np.uint8), "one_u8"),
        numpy_helper.from_array(np.array(3, np.uint8), "three_u8"),
        numpy_helper.from_array(np.array(2, np.uint8), "two_u8"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero_u8"),
        numpy_helper.from_array(np.array(200, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array([0, 1, 2, 3, 9, 9, 9, 9, 9, 9],
                     np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "Wrow"], ["rowc"]),   # (1,2,30,1)
        # robust presence per color (any count -> bool)
        helper.make_node("Slice", ["rowc", "z0", "i1", "ax1"], ["c1cnt"]),
        helper.make_node("Slice", ["rowc", "i1", "i2", "ax1"], ["c3cnt"]),
        helper.make_node("Cast", ["c1cnt"], ["c1_b"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["c3cnt"], ["c3_b"], to=TensorProto.BOOL),
        helper.make_node("Or", ["c1_b", "c3_b"], ["rowcolor"]),
        # row color value: 3 if color-3 present else 1 (used only where rowcolor)
        helper.make_node("Where", ["c3_b", "three_u8", "one_u8"], ["rowval"]),
        helper.make_node("Conv", ["input", "Wcol"], ["colc"]),   # (1,1,1,30)
        helper.make_node("Cast", ["colc"], ["c2_b"], to=TensorProto.BOOL),
        helper.make_node("ReduceMax", ["input"], ["rowpres"],
                         axes=[1, 3], keepdims=1),
        helper.make_node("ReduceMax", ["input"], ["colpres"],
                         axes=[1, 2], keepdims=1),
        helper.make_node("Cast", ["rowpres"], ["rowpres_b"],
                         to=TensorProto.BOOL),
        helper.make_node("Cast", ["colpres"], ["colpres_b"],
                         to=TensorProto.BOOL),
        helper.make_node("Where", ["c2_b", "two_u8", "zero_u8"], ["colsel"]),
        helper.make_node("Not", ["rowcolor"], ["norow_b"]),
        helper.make_node("And", ["rowpres_b", "norow_b"], ["transp"]),
        helper.make_node("Where", ["rowcolor", "rowval", "sent"], ["rowsel"]),
        # ---- big (1,1,30,30) section: 2 tensors, 1-D conditions ----
        helper.make_node("Where", ["transp", "colsel", "rowsel"], ["Lf"]),
        helper.make_node("Where", ["colpres_b", "Lf", "sent"], ["Lf2"]),
        helper.make_node("Equal", ["Lf2", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t024_cross",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
