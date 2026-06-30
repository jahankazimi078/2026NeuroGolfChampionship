#!/usr/bin/env python3
"""Task 154 minimal rebuild: reflect 5-shapes into facing cups.

Rule (verified 266/266 in numpy on train+test+arc-gen):
  The grid (always 15x15, colors {0,2,5}) contains "cup" shapes made of color 2
  (a rectangle open on one side) and color-5 blobs sitting just outside the
  closed wall of a cup. The 2s are preserved exactly. Each output-5 cell is the
  reflection of an input-5 across the nearest closed wall of color 2. Concretely
  a background (color-0) cell p becomes 5 iff, in some axis direction d and for
  some wall distance k in {2,3}: cells p+t*d (t=1..k-1) are color 0, cell p+k*d
  is color 2 (the wall), and cell p+2k*d is color 5 (the source). At most one
  such (d,k) stencil fires per cell. Everything stays within the 15x15 region,
  so we crop to 15x15 for cheap intermediates and pad the result back to 30x30.

Graph (opset 12): Slice input -> 15x15 ; two thin Convs (vertical 13x1 and
horizontal 1x13, reading channels 0/2/5 of the 10-channel one-hot) detect the 8
stencils as linear sums; Greater(sum, count-0.5) gives the AND of the reads;
combine, AND with the background mask, assemble the 3 active output channels and
Pad back to (1,10,30,30). Output is bool (free).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task154.onnx"
TASK = 154
S = 15
CTR = 6  # kernel center (offsets reach +-6)


def build_KV():
    # vertical conv kernel (4 out, 6 in, 13, 1). reads channels 0(zero),2(two),5(five)
    K = np.zeros((4, 6, 13, 1), np.float32)
    di = 0
    for dr in (1, -1):
        for k in (2, 3):
            for t in range(1, k):
                K[di, 0, CTR + dr * t, 0] += 1
            K[di, 2, CTR + dr * k, 0] += 1
            K[di, 5, CTR + dr * 2 * k, 0] += 1
            di += 1
    return K


def build_KH():
    K = np.zeros((4, 6, 1, 13), np.float32)
    di = 0
    for dc in (1, -1):
        for k in (2, 3):
            for t in range(1, k):
                K[di, 0, 0, CTR + dc * t] += 1
            K[di, 2, 0, CTR + dc * k] += 1
            K[di, 5, 0, CTR + dc * 2 * k] += 1
            di += 1
    return K


def build():
    KV = build_KV()
    KH = build_KH()
    # bias so that conv_sum + b > 0  iff  all reads present (sum == count).
    # channel order per conv: (k=2 -> count 3), (k=3 -> count 4) for each dir.
    bV = -(np.array([3, 4, 3, 4], np.float32) - 0.5)
    bH = -(np.array([3, 4, 3, 4], np.float32) - 0.5)

    init = [
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "sl_start"),
        numpy_helper.from_array(np.array([1, 6, S, S], np.int64), "sl_end"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "sl_axes"),
        numpy_helper.from_array(KV.astype(np.float16), "KV"),
        numpy_helper.from_array(KH.astype(np.float16), "KH"),
        numpy_helper.from_array(bV.astype(np.float16), "bV"),
        numpy_helper.from_array(bH.astype(np.float16), "bH"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero_f"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - S, 30 - S], np.int64),
            "pad_out"),
    ]

    nodes = [
        # crop full one-hot input to 15x15 (channels 0..5) and go to fp16
        helper.make_node("Slice", ["input", "sl_start", "sl_end", "sl_axes"],
                         ["x15"]),
        helper.make_node("Cast", ["x15"], ["x15h"], to=TensorProto.FLOAT16),
        # vertical + horizontal stencil sums (fp16)
        helper.make_node("Conv", ["x15h", "KV", "bV"], ["cv"],
                         pads=[CTR, 0, CTR, 0]),
        helper.make_node("Conv", ["x15h", "KH", "bH"], ["ch"],
                         pads=[0, CTR, 0, CTR]),
        # OR across the 4 channels of each conv (biased so any complete stencil > 0)
        helper.make_node("ReduceMax", ["cv"], ["cvm"], axes=[1], keepdims=1),
        helper.make_node("ReduceMax", ["ch"], ["chm"], axes=[1], keepdims=1),
        helper.make_node("Max", ["cvm", "chm"], ["cm"]),  # (1,1,15,15) fp16
        helper.make_node("Greater", ["cm", "zero_f"], ["resb"]),  # bool detector
    ]

    # channel planes from x15: zero(ch0) and two(ch2)
    init += [
        numpy_helper.from_array(np.array([0], np.int64), "c0s"),
        numpy_helper.from_array(np.array([1], np.int64), "c0e"),
        numpy_helper.from_array(np.array([2], np.int64), "c2s"),
        numpy_helper.from_array(np.array([3], np.int64), "c2e"),
        numpy_helper.from_array(np.array([1], np.int64), "ch_ax"),
        numpy_helper.from_array(np.array(2, np.uint8), "two_w"),
        numpy_helper.from_array(np.array(5, np.uint8), "five_w"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero_w"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array(list(range(10)), np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes += [
        helper.make_node("Slice", ["x15h", "c0s", "c0e", "ch_ax"], ["zero_p"]),
        helper.make_node("Slice", ["x15h", "c2s", "c2e", "ch_ax"], ["two_p"]),
        helper.make_node("Greater", ["zero_p", "zero_f"], ["zerob"]),
        helper.make_node("Greater", ["two_p", "zero_f"], ["twob"]),
        # five cells = detector AND background(color0)
        helper.make_node("And", ["resb", "zerob"], ["fiveb"]),
        # label plane M = 5 where five, else 2 where two, else 0 (=color0)
        helper.make_node("Where", ["twob", "two_w", "zero_w"], ["m1"]),
        helper.make_node("Where", ["fiveb", "five_w", "m1"], ["M15"]),  # (1,1,15,15)
        # pad to 30x30 with sentinel 255 so pad cells match no color channel
        helper.make_node("Pad", ["M15", "pad_out", "sent"], ["Mp"],
                         mode="constant"),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t154_reflect",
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
