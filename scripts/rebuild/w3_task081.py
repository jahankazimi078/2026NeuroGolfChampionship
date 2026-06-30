#!/usr/bin/env python3
"""Task 81 minimal rebuild: fill the missing corner of a three-8 2x2 window.

Rule (verified 264/264 in numpy): all grids are 7x7 with colors {0,1,8}.
For every 2x2 window holding exactly three 8s, the missing fourth cell (a 0)
is recolored 1. 8s and other 0s are kept. Equivalently, a cell becomes 1 iff
it is currently 0 AND it is covered by at least one 2x2 window whose 8-count
is exactly 3. The grid is always 7x7 (fixed by the generator), so the in-grid
region is the constant 7x7 block; outside it the padded value grid is a
sentinel that matches no color channel.

Pipeline (all work on the 7x7 grid, fp16 / bool):
  S8  = Slice(input, ch8, 0:7,0:7)            (1,1,7,7) f32  8-mask (0/1)
  s   = Cast(S8, f16)                          (1,1,7,7) f16
  cnt = Conv(s, ones2x2)                        (1,1,6,6) f16  2x2 8-count
  w3  = Greater(cnt, 2.5)  (==3 since integer)  (1,1,6,6) bool
  w3f = Cast(w3, f16)                           (1,1,6,6) f16  three-8 window
  cov = ConvTranspose(w3f, ones2x2)             (1,1,7,7) f16  dilate to cells
  cb  = Cast(Greater(cov,0.5), f16)             (1,1,7,7) f16  covered cell
  one = Sub(1, s)                               (1,1,7,7) f16  cell is 0 (not 8)
  fil = Mul(cb, one)                            (1,1,7,7) f16  fill mask (=1)
  val = Add(Mul(s,8), fil)                      (1,1,7,7) f16  {0,1,8}
  vu8 = Cast(val, uint8); vp = Pad(vu8, 255)    (1,1,30,30) u8
  out = Equal(vp, [0..9] (1,10,1,1))            (1,10,30,30) bool (FREE output)
Channel c fires iff val==c; outside the 7x7 grid val=255 matches nothing.
A three-8 window's missing cell is the only 0 in that window, so multiplying
the dilated coverage by (1-8mask) keeps exactly that cell; 8-cells are
unaffected because (1-s)=0 there.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task081.onnx"
TASK = 81


def build():
    init = [
        numpy_helper.from_array(np.array([8, 0, 0], np.int64), "s800"),
        numpy_helper.from_array(np.array([9, 7, 7], np.int64), "e977"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax123"),
        numpy_helper.from_array(np.ones((1, 1, 2, 2), np.float16), "ones22"),
        numpy_helper.from_array(np.array([2.5], np.float16), "t25"),
        numpy_helper.from_array(np.array([0.5], np.float16), "t05"),
        numpy_helper.from_array(np.array([1.0], np.float16), "c1"),
        numpy_helper.from_array(np.array([8.0], np.float16), "c8"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 23, 23], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # 8-mask cropped to the 7x7 grid (channel 8, rows/cols 0:7)
        helper.make_node("Slice", ["input", "s800", "e977", "ax123"], ["S8"]),
        helper.make_node("Cast", ["S8"], ["s"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["s", "ones22"], ["cnt"]),
        helper.make_node("Greater", ["cnt", "t25"], ["w3"]),
        helper.make_node("Cast", ["w3"], ["w3f"], to=TensorProto.FLOAT16),
        helper.make_node("ConvTranspose", ["w3f", "ones22"], ["cov"]),
        helper.make_node("Greater", ["cov", "t05"], ["covb"]),
        helper.make_node("Cast", ["covb"], ["cb"], to=TensorProto.FLOAT16),
        helper.make_node("Sub", ["c1", "s"], ["one"]),
        helper.make_node("Mul", ["cb", "one"], ["fil"]),
        helper.make_node("Mul", ["s", "c8"], ["eight"]),
        helper.make_node("Add", ["eight", "fil"], ["val"]),
        # one-hot decode at 7x7 (val in {0,1,8}), then pad-out to 30x30 (free).
        helper.make_node("Equal", ["val", "rng"], ["oh"]),
        helper.make_node("Pad", ["oh", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t081_three8fill",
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
