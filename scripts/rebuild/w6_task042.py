#!/usr/bin/env python3
"""Task 042 minimal rebuild: diagonal block-pairs cast perpendicular 8-blocks.

Rule (verified 266/266 = 262 arc-gen + 3 train + 1 test, in numpy):
  The 3-cells form one or more "domino" components: each is two congruent NxN
  solid squares (N in {1,2,3}) on a diagonal of a 2N x 2N bbox (main diagonal
  => squares at TL+BR; anti => TR+BL). For each component two NxN blocks of
  color 8 are added, translating each square perpendicular to the diagonal by N:
    main: top -> +(-N,+2N),  bottom -> +(+N,-2N)
    anti: top -> +(-N,-2N),  bottom -> +(+N,+2N)
  Output = original 3-cells preserved plus the new 8-cells (clipped to grid).

Graph (opset 12): detect each (N,orient) pair with a matched Conv whose 1-cell
negative border enforces component isolation; threshold -> 1-hot anchor at the
pair bbox top-left; a grouped (groups=2) ConvTranspose per N stamps the two
8-blocks (main+anti) at the perpendicular offset, with per-N `pads` cropping the
output straight to the original 10x10 frame; per-N stamps are OR-ed (ReduceMax
over the 2 orient channels, then Or across N); cells that are 3 are masked out;
the 10-channel uint8 output is assembled and padded to 30x30.
Conv math is fp16, every other intermediate is bool/uint8.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task042.onnx"
TASK = 42
SIZES = [1, 2, 3]
ORIENTS = ["main", "anti"]
ANCH = {1: 1, 2: 2, 3: 3}   # per-N anchor offset inside stamp kernel
SPANK = {1: 4, 2: 8, 3: 12}  # per-N stamp kernel size (covers offsets)


def pair_kernel(N, orient):
    S = 2 * N
    K = np.full((S + 2, S + 2), -64.0, np.float32)
    for r in range(S):
        for c in range(S):
            top, left = r < N, c < N
            if orient == "main":
                fill = (top and left) or ((not top) and (not left))
            else:
                fill = (top and (not left)) or ((not top) and left)
            if fill:
                K[r + 1, c + 1] = 1.0
    return K


def stamp_kernel(N, orient):
    span, a = SPANK[N], ANCH[N]
    K = np.zeros((span, span), np.float32)
    if orient == "main":
        t8, b8 = (-N, 2 * N), (2 * N, -N)
    else:
        t8, b8 = (-N, -N), (2 * N, 2 * N)
    for (br, bc) in (t8, b8):
        for dr in range(N):
            for dc in range(N):
                K[a + br + dr, a + bc + dc] = 1.0
    return K


def build():
    init = [
        numpy_helper.from_array(np.array([0, 3, 0, 0], np.int64), "s_ch3"),
        numpy_helper.from_array(np.array([1, 4, 10, 10], np.int64), "e_ch3"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(
            np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), "pad1"),
        numpy_helper.from_array(np.array([0.5], np.float16), "half"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pad30"),
    ]
    for N in SIZES:
        kk = np.stack([pair_kernel(N, o) for o in ORIENTS])[:, None]
        init.append(numpy_helper.from_array(kk.astype(np.float16), f"kp{N}"))
        init.append(numpy_helper.from_array(
            np.array([2 * N * N - 0.5], np.float16), f"thr{N}"))
        sw = np.stack([stamp_kernel(N, o) for o in ORIENTS])[:, None]
        init.append(numpy_helper.from_array(sw.astype(np.float16), f"ks{N}"))

    nodes = [
        helper.make_node("Slice", ["input", "s_ch3", "e_ch3", "ax"], ["m3_f"]),
        helper.make_node("Cast", ["m3_f"], ["m3_h"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["m3_f"], ["is3_b"], to=TensorProto.BOOL),
        helper.make_node("Pad", ["m3_h", "pad1"], ["mp_h"]),
    ]
    or_inputs = []
    for N in SIZES:
        hs = 11 - 2 * N
        a = ANCH[N]
        full = (hs - 1) + SPANK[N]
        # CT output origin is (+a, +a); crop to original [a : a+10]
        ps = a
        pe = full - (a + 10)
        nodes.append(helper.make_node("Conv", ["mp_h", f"kp{N}"], [f"sc{N}"]))
        nodes.append(helper.make_node(
            "Greater", [f"sc{N}", f"thr{N}"], [f"hit{N}_b"]))
        nodes.append(helper.make_node(
            "Cast", [f"hit{N}_b"], [f"hit{N}_h"], to=TensorProto.FLOAT16))
        nodes.append(helper.make_node(
            "ConvTranspose", [f"hit{N}_h", f"ks{N}"], [f"ct{N}"],
            group=2, pads=[ps, ps, pe, pe]))
        # reduce the 2 orient channels to one (fp16 max) per N
        nodes.append(helper.make_node(
            "ReduceMax", [f"ct{N}"], [f"redf{N}"], axes=[1], keepdims=1))
        or_inputs.append(f"redf{N}")

    # max over all 3 sizes, then a single threshold -> bool 8-mask
    nodes.append(helper.make_node("Concat", or_inputs, ["all_h"], axis=1))
    nodes.append(helper.make_node(
        "ReduceMax", ["all_h"], ["allmax_h"], axes=[1], keepdims=1))
    nodes.append(helper.make_node(
        "Greater", ["allmax_h", "half"], ["raw8_b"]))
    nodes.append(helper.make_node("Not", ["is3_b"], ["not3_b"]))
    nodes.append(helper.make_node("And", ["raw8_b", "not3_b"], ["is8_b"]))
    nodes.append(helper.make_node("Or", ["is3_b", "is8_b"], ["nz_b"]))
    nodes.append(helper.make_node("Not", ["nz_b"], ["bg_b"]))
    # cast the three live channels to uint8; broadcast a uint8 zero for the rest
    nodes.append(helper.make_node("Cast", ["bg_b"], ["bg_u"],
                                  to=TensorProto.UINT8))
    nodes.append(helper.make_node("Cast", ["is3_b"], ["is3_u"],
                                  to=TensorProto.UINT8))
    nodes.append(helper.make_node("Cast", ["is8_b"], ["is8_u"],
                                  to=TensorProto.UINT8))
    # uint8 zero channel (is3 AND NOT is3 is always false), shaped like the rest
    nodes.append(helper.make_node("And", ["is3_b", "not3_b"], ["zero_b"]))
    nodes.append(helper.make_node("Cast", ["zero_b"], ["zero_u"],
                                  to=TensorProto.UINT8))
    chans = ["bg_u", "zero_u", "zero_u", "is3_u", "zero_u", "zero_u",
             "zero_u", "zero_u", "is8_u", "zero_u"]
    nodes.append(helper.make_node("Concat", chans, ["o10_u"], axis=1))
    nodes.append(helper.make_node("Pad", ["o10_u", "pad30"], ["output"]))

    graph = helper.make_graph(
        nodes, "t042",
        [helper.make_tensor_value_info(
            "input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info(
            "output", TensorProto.UINT8, [1, 10, 30, 30])],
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
