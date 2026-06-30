#!/usr/bin/env python3
"""Task 11 minimal rebuild: 3x3 meta-grid 'map block' upscale.

Rule (verified 267/267 in numpy): the 11x11 input is a 3x3 meta-grid of 3x3
blocks separated by full 5-lines at rows/cols 3 and 7. Exactly one block
contains no color-8 cell; that block is the "map". Output block (R,C) is
filled entirely with map[R][C]; the 5-separator lines are kept; everything
else is 0. Block colors are always in {0,2,3,4,6} (never 5 inside a block,
never 8 inside the map block, and 5 only ever appears on the separators).

Graph (opset 12, ir_version 8):
  g30   = Conv1x1(input, [0..9])               (1,1,30,30) f32   value grid
  g     = Slice(g30, 0:11,0:11) -> Cast f16    (1,1,11,11)
  c8f   = Conv(input, w8(ch8=ones3x3), str4)   (1,1,7,7)  f32    8s per block
  cnt8  = Slice(c8f, 0:3,0:3)                   (1,1,3,3)  f32
  ismap = Relu(1 - cnt8) -> Cast f16            (1,1,3,3)        1 at map block
  up    = ConvTranspose(ismap, ones3x3, str4)  (1,1,11,11)      map-block mask
  mg    = Mul(g, up)                            (1,1,11,11)      only map block
  t1    = MatMul(Sr, mg)                        (1,1,3,11)       fold block-rows
  mc    = MatMul(t1, Sc)                        (1,1,3,3)        map colors
  fill  = ConvTranspose(mc, ones3x3, str4)      (1,1,11,11)      upscale 3x
  val   = Add(fill, sep) -> Cast uint8           (1,1,11,11)     +5 separators
  vp    = Pad(val, sentinel=255) -> (1,1,30,30)
  out   = Equal(vp, [0..9] (1,10,1,1))           (1,10,30,30) bool  (FREE output)

The ones3x3 ConvTranspose kernel is shared by the upsample and fill steps.
Sr (3,11) sums the three meta-block-rows; Sc (11,3) sums the meta-block-cols;
since only the map block is nonzero in mg, the fold extracts its 3x3 colors.
8-counts are computed with a strided Conv whose weight is ones only on the
channel-8 plane, avoiding any 10-channel intermediate.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task011.onnx"
TASK = 11

BS = [0, 4, 8]  # block-row/col top-left offsets within the 11x11 grid


def build():
    # fold matrices: Sr[i, 4*bi + i] = 1 ; Sc = Sr.T
    Sr = np.zeros((3, 11), np.float16)
    for i in range(3):
        for bi in BS:
            Sr[i, bi + i] = 1.0
    Sc = Sr.T.copy()

    sep_const = np.zeros((1, 1, 11, 11), np.float16)
    sep_const[0, 0, [3, 7], :] = 5.0
    sep_const[0, 0, :, [3, 7]] = 5.0

    # count-8 conv weight: ones on the channel-8 3x3 plane, zero elsewhere
    w8 = np.zeros((1, 10, 3, 3), np.float32)
    w8[0, 8] = 1.0

    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "w_val"),
        numpy_helper.from_array(w8, "w8"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "s00"),
        numpy_helper.from_array(np.array([11, 11], np.int64), "e1111"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "e33"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(
            np.ones((1, 1, 3, 3), np.float16), "ones33"),
        numpy_helper.from_array(np.array([0], np.float32), "zero_f"),
        numpy_helper.from_array(Sr.reshape(1, 1, 3, 11), "Sr"),
        numpy_helper.from_array(Sc.reshape(1, 1, 11, 3), "Sc"),
        numpy_helper.from_array(sep_const, "sep"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 19, 19], np.int64), "pads"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w_val"], ["g30"]),
        helper.make_node("Slice", ["g30", "s00", "e1111", "ax23"], ["g32"]),
        helper.make_node("Cast", ["g32"], ["g"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["input", "w8"], ["c8f"], strides=[4, 4]),
        helper.make_node("Slice", ["c8f", "s00", "e33", "ax23"], ["cnt8"]),
        helper.make_node("Equal", ["cnt8", "zero_f"], ["is0"]),
        helper.make_node("Cast", ["is0"], ["ismap"], to=TensorProto.FLOAT16),
        helper.make_node("ConvTranspose", ["ismap", "ones33"], ["up"],
                         strides=[4, 4]),
        helper.make_node("Mul", ["g", "up"], ["mg"]),
        helper.make_node("MatMul", ["Sr", "mg"], ["t1"]),
        helper.make_node("MatMul", ["t1", "Sc"], ["mc"]),
        helper.make_node("ConvTranspose", ["mc", "ones33"], ["fill"],
                         strides=[4, 4]),
        helper.make_node("Add", ["fill", "sep"], ["val"]),
        helper.make_node("Cast", ["val"], ["val_u8"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["val_u8", "pads", "sent"], ["vp"]),
        helper.make_node("Equal", ["vp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t011_mapblock",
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
