#!/usr/bin/env python3
"""Task 156 minimal rebuild: two solid 4-rectangles, hollow each and fill
interior by relative area (larger -> 2, smaller -> 1).

Rule (verified 265/265 in numpy): input is a 10x10 grid (colors {0,4}) with
exactly two solid axis-aligned rectangles of 4.  Each rectangle's strict
interior (the 3x3 erosion of the 4-mask) is recolored; the larger-AREA
rectangle's interior becomes 2, the smaller becomes 1; the 1-thick border of
4s and the 0 background are kept.  The two rectangles are always vertically
separated (never share a row), so per-row width = that row's rectangle width
and the rectangle area = width * (run length of nonzero-width rows).

Graph (opset 12, ir_version 8).  Everything lives in the 10x10 plane / a
(1,1,10,1) row vector, so all intermediates are tiny.

  m4    = Slice(input, ch=4, 0:10,0:10)              (1,1,10,10) f32  4-mask
  er    = Conv(m4, ones3x3, pads=1)                  (1,1,10,10) f32  3x3 sum
  inter = Greater(er, 8.5)                           (1,1,10,10) bool 3x3 erosion
  w     = ReduceSum(m4, axis=3)                      (1,1,10,1)  f32  row width
  v     = Cast(Greater(w,0.5))                       (1,1,10,1)  f32  row nonzero
  # run length of v along the row axis (axis=2) via cumsum + MaxPool-prefix-max,
  # forward and backward (reverse with negative-step Slice):
  Hrun  = (fwd + bwd - 1) * v                        (1,1,10,1)  f32  rect height
  Arow  = w * Hrun                                   (1,1,10,1)  f32  rect area
  maxA  = ReduceMax(Arow)                            ()          f32
  big   = Equal(Arow, maxA)                          (1,1,10,1)  bool larger rect rows
  # assemble one-hot 10x10 channels, Pad to 30x30 bool (free output):
  ch0 = Less(m4,0.5); ch4 = And(m4>0.5, Not inter)
  ch2 = And(inter, big); ch1 = And(inter, Not big); ch3/5..9 = false
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task156.onnx"
TASK = 156


def build():
    init = [
        # Slice params: channel 4, rows 0:10, cols 0:10  (axes 1,2,3)
        numpy_helper.from_array(np.array([4, 0, 0], np.int64), "sl_s"),
        numpy_helper.from_array(np.array([5, 10, 10], np.int64), "sl_e"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_ax"),
        # 3x3 ones conv kernel
        numpy_helper.from_array(np.ones((1, 1, 3, 3), np.float32), "ones3"),
        numpy_helper.from_array(np.array(8.5, np.float32), "t85"),
        numpy_helper.from_array(np.array(0.5, np.float32), "t05"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        # reverse-slice params along axis 2 (length 10): [9 .. 0] step -1
        numpy_helper.from_array(np.array([9], np.int64), "rv_s"),
        numpy_helper.from_array(np.array([-11], np.int64), "rv_e"),
        numpy_helper.from_array(np.array([2], np.int64), "rv_ax"),
        numpy_helper.from_array(np.array([-1], np.int64), "rv_st"),
        # false (1,1,10,10) uint8 plane for empty channels
        numpy_helper.from_array(np.zeros((1, 1, 10, 10), np.uint8), "false10"),
        # pad (1,10,10,10) -> (1,10,30,30): pad rows/cols after by 20
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "pf"),
    ]

    def runlen_dir(vin, tag, reverse):
        """Append forward (reverse=False) / backward run-length nodes; return
        output name (1,1,10,1) f32 inclusive run length along axis 2."""
        ns = []
        src = vin
        if reverse:
            ns.append(helper.make_node(
                "Slice", [vin, "rv_s", "rv_e", "rv_ax", "rv_st"],
                [f"vrev_{tag}"]))
            src = f"vrev_{tag}"
        ns += [
            helper.make_node("CumSum", [src, "ax2c"], [f"c_{tag}"]),
            helper.make_node("Sub", ["one", src], [f"nv_{tag}"]),
            helper.make_node("Mul", [f"nv_{tag}", f"c_{tag}"], [f"z_{tag}"]),
            helper.make_node("MaxPool", [f"z_{tag}"], [f"mx_{tag}"],
                             kernel_shape=[10, 1], pads=[9, 0, 0, 0],
                             strides=[1, 1]),
            helper.make_node("Sub", [f"c_{tag}", f"mx_{tag}"], [f"d_{tag}"]),
            helper.make_node("Mul", [f"d_{tag}", src], [f"r_{tag}"]),
        ]
        out = f"r_{tag}"
        if reverse:
            ns.append(helper.make_node(
                "Slice", [out, "rv_s", "rv_e", "rv_ax", "rv_st"],
                [f"rfix_{tag}"]))
            out = f"rfix_{tag}"
        return ns, out

    init.append(numpy_helper.from_array(np.array(2, np.int64), "ax2c"))

    nodes = [
        helper.make_node("Slice", ["input", "sl_s", "sl_e", "sl_ax"], ["m4"]),
        helper.make_node("Conv", ["m4", "ones3"], ["er"], pads=[1, 1, 1, 1]),
        helper.make_node("Greater", ["er", "t85"], ["inter"]),
        helper.make_node("ReduceSum", ["m4"], ["w"], axes=[3], keepdims=1),
        helper.make_node("Greater", ["w", "t05"], ["vb"]),
        helper.make_node("Cast", ["vb"], ["v"], to=TensorProto.FLOAT),
    ]
    fn, fout = runlen_dir("v", "f", False)
    bn, bout = runlen_dir("v", "b", True)
    nodes += fn + bn
    nodes += [
        # Hrun = (fwd + bwd - 1) * v ; Arow = w * Hrun
        helper.make_node("Add", [fout, bout], ["hsum"]),
        helper.make_node("Sub", ["hsum", "one"], ["hm1"]),
        helper.make_node("Mul", ["hm1", "v"], ["Hrun"]),
        helper.make_node("Mul", ["w", "Hrun"], ["Arow"]),
        helper.make_node("ReduceMax", ["Arow"], ["maxA"], keepdims=1),
        helper.make_node("Equal", ["Arow", "maxA"], ["big"]),
        # channel masks (bool)
        helper.make_node("Greater", ["m4", "t05"], ["m4b"]),
        helper.make_node("Not", ["m4b"], ["ch0b"]),      # cells that are 0
        helper.make_node("Not", ["inter"], ["notint"]),
        helper.make_node("And", ["m4b", "notint"], ["ch4b"]),  # border 4s
        helper.make_node("And", ["inter", "big"], ["ch2b"]),   # large interior -> 2
        helper.make_node("Not", ["big"], ["small"]),
        helper.make_node("And", ["inter", "small"], ["ch1b"]),  # small interior -> 1
        # cast masks to uint8 to match false10 / pad dtype
        helper.make_node("Cast", ["ch0b"], ["ch0"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["ch1b"], ["ch1"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["ch2b"], ["ch2"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["ch4b"], ["ch4"], to=TensorProto.UINT8),
        # assemble channels 0..9 then pad
        helper.make_node(
            "Concat",
            ["ch0", "ch1", "ch2", "false10", "ch4",
             "false10", "false10", "false10", "false10", "false10"],
            ["grid"], axis=1),
        helper.make_node("Pad", ["grid", "pads", "pf"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t156_two_rect_fill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
