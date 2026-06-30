#!/usr/bin/env python3
"""Task 242 minimal rebuild: fill the 3x3 hole of a mirror-symmetric 16x16 grid.

Rule (verified 266/266 in numpy): the input is a fixed 16x16 grid with both
horizontal (c<->15-c) and vertical (r<->15-r) mirror symmetry, occluded by a
single contiguous 3x3 block of 0s at a variable position. The output is the 3x3
patch that fills the hole, recovered from the symmetry. Colors in the grid are
always 1-9, so 0 appears only inside the hole. Because 0 < every real color, the
recovered value plane is the elementwise MAX over {v, flipH(v), flipV(v),
flip180(v)} of the value-index grid v. max-of-4-flips is the maximally robust
principled rule: it recovers every hole cell except the 4 dead-center positions
(hole at rows/cols {6,7}) where ALL mirror images of a center cell also lie in
the hole and recovery is impossible by symmetry -- the generator never places
the hole there. flipH alone would fail whenever the hole straddles the vertical
center (28/196 positions), so all four flips are kept.

Everything is done on a single-channel value plane (1,1,16,16), so no 10-channel
intermediates: only the final 3x3 patch is decoded to one-hot (free output).

Graph (opset 12, ir_version 8):
  v30  = Conv1x1(input,[0..9])                        (1,1,30,30) f32  value grid
  v    = Slice(v30,0:16,0:16) -> Cast f16             (1,1,16,16)
  fH   = Slice(v, c reversed)                          (1,1,16,16)  horiz mirror
  fV   = Slice(v, r reversed)                          (1,1,16,16)  vert  mirror
  f180 = Slice(fH, r reversed)                         (1,1,16,16)  180 mirror
  rec  = Max(v,fH,fV,f180)                             (1,1,16,16)  repaired plane
  hb   = Equal(v,0) -> Cast f16                        (1,1,16,16)  hole indicator
  rh   = ReduceMax(hb, ax3)                            (1,1,16,1)   hole-row mask
  ch   = ReduceMax(hb, ax2)                            (1,1,1,16)   hole-col mask
  cr   = Mul(MatMul(TriL,rh), rh)                      (1,1,16,1)   1,2,3 at hole rows
  cc   = Mul(MatMul(ch,TriU), ch)                      (1,1,1,16)   1,2,3 at hole cols
  Rsel = Reshape(Cast(Equal(cr,K)))                    (1,1,3,16)
  Csel = Transpose(Reshape(Cast(Equal(cc,K))))         (1,1,16,3)
  t    = MatMul(Rsel, rec)                             (1,1,3,16)
  patch= MatMul(t, Csel)                               (1,1,3,3)    recovered colors
  oh   = Equal(patch, RNG)   RNG=[0..9] (1,10,1,1)     (1,10,3,3) bool
  output = Pad(oh -> 30x30, value 0)                   (1,10,30,30) bool (FREE)
Channel c fires iff the recovered color == c; channel 0 would fire only if a
recovered color were 0, which never happens (real colors are 1-9), so each hole
cell lights exactly one channel. Pad region is False (<=0) as required.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task242.onnx"
TASK = 242


def build():
    TriL = np.tril(np.ones((16, 16), np.float16))
    TriU = TriL.T.copy()
    K = np.array([1, 2, 3], np.float16).reshape(3, 1, 1, 1)
    RNG = np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1)
    pads = np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64)

    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "w_val"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "s00"),
        numpy_helper.from_array(np.array([16, 16], np.int64), "e16"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array([15], np.int64), "rstart"),
        numpy_helper.from_array(np.array([-17], np.int64), "rend"),
        numpy_helper.from_array(np.array([-1], np.int64), "rstep"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array(0, np.float16), "zero"),
        numpy_helper.from_array(TriL, "TriL"),
        numpy_helper.from_array(TriU, "TriU"),
        numpy_helper.from_array(K, "K"),
        numpy_helper.from_array(np.array([1, 1, 3, 16], np.int64), "shp"),
        numpy_helper.from_array(RNG, "RNG"),
        numpy_helper.from_array(pads, "pads"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w_val"], ["v30"]),
        helper.make_node("Slice", ["v30", "s00", "e16", "ax23"], ["v32"]),
        helper.make_node("Cast", ["v32"], ["v"], to=TensorProto.FLOAT16),
        helper.make_node("Slice", ["v", "rstart", "rend", "ax3", "rstep"], ["fH"]),
        helper.make_node("Slice", ["v", "rstart", "rend", "ax2", "rstep"], ["fV"]),
        helper.make_node("Slice", ["fH", "rstart", "rend", "ax2", "rstep"], ["f180"]),
        helper.make_node("Max", ["v", "fH", "fV", "f180"], ["rec"]),
        helper.make_node("Equal", ["v", "zero"], ["hbb"]),
        helper.make_node("Cast", ["hbb"], ["hb"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceMax", ["hb"], ["rh"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["hb"], ["ch"], axes=[2], keepdims=1),
        helper.make_node("MatMul", ["TriL", "rh"], ["crM"]),
        helper.make_node("Mul", ["crM", "rh"], ["cr"]),
        helper.make_node("MatMul", ["ch", "TriU"], ["ccM"]),
        helper.make_node("Mul", ["ccM", "ch"], ["cc"]),
        helper.make_node("Equal", ["cr", "K"], ["Rb"]),
        helper.make_node("Equal", ["cc", "K"], ["Cb"]),
        helper.make_node("Cast", ["Rb"], ["Rf"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["Cb"], ["Cf0"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["Rf", "shp"], ["Rsel"]),
        helper.make_node("Reshape", ["Cf0", "shp"], ["Cf"]),
        helper.make_node("Transpose", ["Cf"], ["Csel"], perm=[0, 1, 3, 2]),
        helper.make_node("MatMul", ["Rsel", "rec"], ["t"]),
        helper.make_node("MatMul", ["t", "Csel"], ["patch"]),
        helper.make_node("Equal", ["patch", "RNG"], ["ohb"]),
        helper.make_node("Cast", ["ohb"], ["oh"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["oh", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t242_symfill",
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
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
