#!/usr/bin/env python3
"""Task 59 minimal rebuild: max-marker-count meta-cell fill.

Rule (verified 266/266 in numpy): the 11x11 input is a 3x3 meta-grid of 3x3
blocks separated by full 5-lines at rows/cols 3 and 7. Each block contains some
scattered single-color markers (exactly one marker color per grid, in 1..9, not
5). Count the markers in each of the 9 blocks; every block achieving the maximum
count is filled entirely with the marker color; all other markers are erased.
The 5-separator lines are kept. Ties (several blocks reaching the max) all fill.

Key facts exploited:
 - one marker color per grid, so a block's marker-color * count is a single
   scalar `mc` shared by every block: val_block = mc * cnt_block. Hence
   mc = GlobalMax(val) / GlobalMax(cnt), no large value plane needed.
 - winning blocks never overlap the separators, so val = mc*fill + 5*sep.

Graph (opset 12, ir_version 8):
  cnt7 = Conv(input, w_cnt,   str4)            (1,1,7,7) f32  marker counts*
  val7 = Conv(input, w_valcnt,str4)            (1,1,7,7) f32  color*count*
  cnt  = Slice(cnt7, 0:3,0:3)                  (1,1,3,3) f32  the 3x3 blocks
  mx   = GlobalMaxPool(cnt)                    (1,1,1,1) f32  max block count
  vmx  = GlobalMaxPool(val7)                   (1,1,1,1) f32  max color*count
  mc   = Div(vmx, mx) -> Cast f16              (1,1,1,1)      marker color value
  win  = GreaterOrEqual(cnt, mx) -> Cast f16   (1,1,3,3)      winning blocks
  fill = ConvTranspose(win, ones3x3, str4)     (1,1,11,11) f16 block-fill mask
  mcf  = Mul(fill, mc)                         (1,1,11,11) f16 marker color field
  val  = Add(mcf, sep) -> Cast uint8           (1,1,11,11)    +5 separators
  vp   = Pad(val, sentinel=255)                (1,1,30,30) uint8
  out  = Equal(vp, [0..9] (1,10,1,1))          (1,10,30,30) bool  (FREE output)

* count/value convs use a (1,10,3,3) weight nonzero only on marker channels
  (1..9 except 5), avoiding any 10-channel spatial intermediate. mc is exact
  because every block shares the same marker color (single color per grid).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task059.onnx"
TASK = 59

BS = [0, 4, 8]  # block top-left offsets within the 11x11 grid
MK = [c for c in range(10) if c not in (0, 5)]  # marker channels


def build():
    w_cnt = np.zeros((1, 10, 3, 3), np.float32)
    w_valcnt = np.zeros((1, 10, 3, 3), np.float32)
    for c in MK:
        w_cnt[0, c] = 1.0
        w_valcnt[0, c] = float(c)

    sep_const = np.zeros((1, 1, 11, 11), np.float16)
    sep_const[0, 0, [3, 7], :] = 5.0
    sep_const[0, 0, :, [3, 7]] = 5.0

    init = [
        numpy_helper.from_array(w_cnt, "w_cnt"),
        numpy_helper.from_array(w_valcnt, "w_valcnt"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "s00"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "e33"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.ones((1, 1, 3, 3), np.float16), "ones33"),
        numpy_helper.from_array(sep_const, "sep"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 19, 19], np.int64), "pads"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w_cnt"], ["cnt7"], strides=[4, 4]),
        helper.make_node("Conv", ["input", "w_valcnt"], ["val7"],
                         strides=[4, 4]),
        helper.make_node("Slice", ["cnt7", "s00", "e33", "ax23"], ["cnt"]),
        helper.make_node("GlobalMaxPool", ["cnt"], ["mx"]),
        helper.make_node("GlobalMaxPool", ["val7"], ["vmx"]),
        helper.make_node("Div", ["vmx", "mx"], ["mc32"]),
        helper.make_node("Cast", ["mc32"], ["mc"], to=TensorProto.FLOAT16),
        helper.make_node("GreaterOrEqual", ["cnt", "mx"], ["winb"]),
        helper.make_node("Cast", ["winb"], ["win"], to=TensorProto.FLOAT16),
        helper.make_node("ConvTranspose", ["win", "ones33"], ["fill"],
                         strides=[4, 4]),
        helper.make_node("Mul", ["fill", "mc"], ["mcf"]),
        helper.make_node("Add", ["mcf", "sep"], ["val"]),
        helper.make_node("Cast", ["val"], ["val_u8"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["val_u8", "pads", "sent"], ["vp"]),
        helper.make_node("Equal", ["vp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t059_maxcount_fill",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
