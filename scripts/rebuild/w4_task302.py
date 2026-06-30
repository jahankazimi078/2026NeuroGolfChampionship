#!/usr/bin/env python3
"""Task 302 minimal rebuild: fill hollow 5-boxes by interior size.

Rule (verified 266/266 in numpy over train+test+arc-gen): input has only colors
0 and 5. The 5-cells draw hollow square box borders of outer side os in {3,4,5}
(interior square side s = os-2 in {1,2,3}). Each box's interior (all 0) is filled
with colour s+5  (1x1 interior -> 6, 2x2 -> 7, 3x3 -> 8). Borders and background
0s are unchanged. Every example grid is 12x12 (same as the current best model,
which already crops to 12x12); hidden examples share the arc-gen distribution.

Graph (opset 12), works entirely at 12x12 to keep intermediates tiny:
  in12  = Slice(input, h/w 0:12)                        (1,10,12,12) f32
  det   = Conv(in12, DK, bias=-(s*s-1))                 (1,3,12,12)  f32
          DK[o] weighs channel-5 by the os-ring (+1) and channel-0 by the
          interior (+1); same-pad k=5. A perfect box scores s*s at the
          interior top-left cell; bias makes it 1 there, <=0 elsewhere.
  hit   = Clip(det, 0, 1)                               (1,3,12,12)  f32  (1 at box)
  stamp = Conv(hit, SK)                                 (1,1,12,12)  f32
          SK[0,o] places the fill colour 6/7/8 over the s x s interior block.
  five  = Slice(in12 chan 5) ; box = five*5             (1,1,12,12)  f32
  colg  = stamp + box                                   colour value per cell
  pres  = ReduceSum(in12, chan)                         (1,1,12,12)  1 on real cell
  M     = colg where pres>0 else 99 (sentinel)
  out12 = Equal(M, range(10))                           (1,10,12,12) bool
  output= Pad(out12 -> 30x30)                           bool  (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task302.onnx"
TASK = 302
SIZES = [3, 4, 5]
FP = TensorProto.FLOAT16
NP_FP = np.float16
IS0, IS5 = 0, 5  # input channels


def det_kernel():
    # detect on the is5 mask only: ring +1, interior -100 (a 5 anywhere inside
    # the would-be hollow square kills the match).  Single input channel.
    K = np.zeros((3, 1, 5, 5), NP_FP)
    for idx, s in enumerate(SIZES):
        pat = np.zeros((s, s), NP_FP)
        pat[0, :] = 1; pat[s - 1, :] = 1; pat[:, 0] = 1; pat[:, s - 1] = 1
        pat[1:s - 1, 1:s - 1] = -100
        K[idx, 0, :s, :s] = pat
    return K


def det_bias():
    # perfect hollow box scores its perimeter (4s-4); bias makes that 1.
    return np.array([-(4 * s - 4 - 1) for s in SIZES], NP_FP)


def stamp_kernel():
    K = np.zeros((1, 3, 5, 5), NP_FP)
    for idx, s in enumerate(SIZES):
        col = 6 + idx
        for a in range(1, s - 1):
            for b in range(1, s - 1):
                K[0, idx, 4 - a, 4 - b] = col
    return K


def build():
    init = [
        # slice channel 0 (is0) and channel 5 (is5), each cropped to 12x12
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "ax0123"),
        numpy_helper.from_array(np.array([0, 5, 0, 0], np.int64), "s5_s"),
        numpy_helper.from_array(np.array([1, 6, 12, 12], np.int64), "s5_e"),
        numpy_helper.from_array(det_kernel(), "dk"),
        numpy_helper.from_array(det_bias(), "db"),
        numpy_helper.from_array(stamp_kernel(), "sk"),
        numpy_helper.from_array(np.array(5.0, NP_FP), "fivev"),
        numpy_helper.from_array(np.array(0.0, NP_FP), "zerof"),
        numpy_helper.from_array(np.array(1.0, NP_FP), "onef"),
        # pad 12x12 -> 30x30 (bottom/right on H,W)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 18, 18], np.int64), "pad30"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s5_s", "s5_e", "ax0123"], ["z5"]),
        helper.make_node("Cast", ["z5"], ["z5h"], to=FP),
        helper.make_node("Conv", ["z5h", "dk", "db"], ["det"],
                         kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
        helper.make_node("Clip", ["det", "zerof", "onef"], ["hit"]),
        helper.make_node("Conv", ["hit", "sk"], ["stamp"],
                         kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
        # colour value (fp16): fill (6/7/8) + 5*is5 border; background -> 0.
        # Every grid is 12x12, so the crop contains no padding cells; the only
        # pad region is outside 12x12, filled with the sentinel by Pad below.
        helper.make_node("Mul", ["z5h", "fivev"], ["box"]),
        helper.make_node("Add", ["stamp", "box"], ["colg"]),
        helper.make_node("Cast", ["colg"], ["M"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["M", "pad30", "sentu"], ["M30"]),
        helper.make_node("Equal", ["M30", "rngu"], ["output"]),
    ]
    init.append(numpy_helper.from_array(np.array(99, np.uint8), "sentu"))
    init.append(numpy_helper.from_array(
        np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rngu"))
    graph = helper.make_graph(
        nodes, "t302_fillboxes",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
