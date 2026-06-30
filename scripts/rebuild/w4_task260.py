#!/usr/bin/env python3
"""Task 260 minimal rebuild: diagonal ray + triangle-reflected ray(s).

Rule (verified 266/266 over train+test+arc-gen):
  Each input has background 0, a filler color 5, and exactly one other color C.
  The C cells lie on a single diagonal at offset d0 = c - r (constant).
  Up to two right-triangles of 5s sit against this diagonal, one on each side.
  Output is drawn entirely in color C and consists of FULL diagonal rays:
    - the base ray at offset d0 (drawn only where the input C cells already are,
      i.e. exactly the input C cells), plus
    - for each side that has 5s, one extra full ray at offset
      d0 +/- (L + 2), where L is the triangle leg and the triangle has
      L*(L+1)/2 fives, so L = (-1 + sqrt(1 + 8*nSide)) / 2.

ONNX formulation (no per-component labeling needed):
  D[r,c] = c - r  (constant 10x10).
  Cmask  = cells that are non-bg and non-5; Fmask = cells that are 5.
  d0  = sum(D*Cmask) / sum(Cmask)                     (mean offset of C cells)
  nR  = sum(Fmask * (D > d0));  nL = sum(Fmask * (D < d0))
  offR = d0 + (-1+sqrt(1+8*nR))/2 + 2  (used only if nR>0)
  offL = d0 - (-1+sqrt(1+8*nL))/2 - 2  (used only if nL>0)
  AC = (|D-d0|<.5) | (nR>0 & |D-offR|<.5) | (nL>0 & |D-offL|<.5)
  v[c] = 1 iff color c present AND c not in {0,5}     (one-hot of C)
  output[c,r,col] = v[c] * pad(AC) -> (1,10,30,30) uint8 (thresholded >0).

Note the BASE ray is realized as the diagonal mask |D-d0|<.5 over the 10x10
region; since C cells are confined to the same diagonal and the diagonal is
fully drawn in every output, this equals the true output base ray.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task260.onnx"
TASK = 260


def build():
    H = np.float16
    D = np.array([[c - r for c in range(10)] for r in range(10)],
                 H).reshape(1, 1, 10, 10)
    # channel mask: 1 for colors 1,2,3,4,6,7,8,9 ; 0 for 0 and 5
    m10 = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1, 1], H).reshape(1, 10)

    init = [
        numpy_helper.from_array(D, "D"),
        numpy_helper.from_array(m10, "m10"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax123"),
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "s0005"),
        numpy_helper.from_array(np.array([1, 10, 10], np.int64), "s11010"),
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "s5005"),
        numpy_helper.from_array(np.array([6, 10, 10], np.int64), "s61010"),
        numpy_helper.from_array(np.array(0.0, H), "f0"),
        numpy_helper.from_array(np.array(0.5, H), "fhalf"),
        numpy_helper.from_array(np.array(1.0, H), "f1"),
        numpy_helper.from_array(np.array(2.0, H), "f2"),
        numpy_helper.from_array(np.array(8.0, H), "f8"),
        numpy_helper.from_array(np.arange(10, dtype=H).reshape(1, 10),
                                "arange10"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rngu"),
        numpy_helper.from_array(np.array(100, np.uint8), "u100"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
    ]

    nodes = [
        # ch0r = X[:, 0:1, 0:10, 0:10] ; Fmask = X[:, 5:6, 0:10, 0:10]  (->fp16)
        helper.make_node("Slice", ["input", "s0005", "s11010", "ax123"],
                         ["ch0rf"]),
        helper.make_node("Cast", ["ch0rf"], ["ch0r"], to=TensorProto.FLOAT16),
        helper.make_node("Slice", ["input", "s5005", "s61010", "ax123"],
                         ["Fmaskf"]),
        helper.make_node("Cast", ["Fmaskf"], ["Fmask"], to=TensorProto.FLOAT16),
        # Cmask = 1 - ch0r - Fmask  (cells that are the lone color C)
        helper.make_node("Sub", ["f1", "ch0r"], ["tmp1"]),
        helper.make_node("Sub", ["tmp1", "Fmask"], ["Cmask"]),  # (1,1,10,10)

        # d0 = sum(D*Cmask) / sum(Cmask)
        helper.make_node("Mul", ["D", "Cmask"], ["DC"]),
        helper.make_node("ReduceSum", ["DC"], ["sDC"], axes=[2, 3],
                         keepdims=1),
        helper.make_node("ReduceSum", ["Cmask"], ["sC"], axes=[2, 3],
                         keepdims=1),
        helper.make_node("Div", ["sDC", "sC"], ["d0"]),  # (1,1,1,1)

        # nR = sum(Fmask*(D>d0)) ; nL = total5 - nR
        helper.make_node("Greater", ["D", "d0"], ["maskR"]),  # bool
        helper.make_node("Cast", ["maskR"], ["maskRf"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["Fmask", "maskRf"], ["FR"]),
        helper.make_node("ReduceSum", ["FR"], ["nR"], axes=[2, 3], keepdims=1),
        helper.make_node("ReduceSum", ["Fmask"], ["n5"], axes=[2, 3],
                         keepdims=1),
        helper.make_node("Sub", ["n5", "nR"], ["nL"]),

        # LR = (-1 + sqrt(1 + 8 nR)) / 2 ; offR = d0 + LR + 2
        helper.make_node("Mul", ["nR", "f8"], ["nR8"]),
        helper.make_node("Add", ["nR8", "f1"], ["nR8p"]),
        helper.make_node("Sqrt", ["nR8p"], ["srR"]),
        helper.make_node("Sub", ["srR", "f1"], ["srRm"]),
        helper.make_node("Div", ["srRm", "f2"], ["LR"]),
        helper.make_node("Add", ["d0", "LR"], ["d0LR"]),
        helper.make_node("Add", ["d0LR", "f2"], ["offR"]),

        # LL ; offL = d0 - LL - 2
        helper.make_node("Mul", ["nL", "f8"], ["nL8"]),
        helper.make_node("Add", ["nL8", "f1"], ["nL8p"]),
        helper.make_node("Sqrt", ["nL8p"], ["srL"]),
        helper.make_node("Sub", ["srL", "f1"], ["srLm"]),
        helper.make_node("Div", ["srLm", "f2"], ["LL"]),
        helper.make_node("Sub", ["d0", "LL"], ["d0LL"]),
        helper.make_node("Sub", ["d0LL", "f2"], ["offL"]),

        # gates: nR>0, nL>0
        helper.make_node("Greater", ["nR", "f0"], ["gR"]),  # bool
        helper.make_node("Greater", ["nL", "f0"], ["gL"]),

        # base ray |D-d0|<0.5
        helper.make_node("Sub", ["D", "d0"], ["Dd0"]),
        helper.make_node("Abs", ["Dd0"], ["aDd0"]),
        helper.make_node("Less", ["aDd0", "fhalf"], ["rayB"]),
        # right ray |D-offR|<0.5 AND gR
        helper.make_node("Sub", ["D", "offR"], ["DoR"]),
        helper.make_node("Abs", ["DoR"], ["aDoR"]),
        helper.make_node("Less", ["aDoR", "fhalf"], ["rayRraw"]),
        helper.make_node("And", ["rayRraw", "gR"], ["rayR"]),
        # left ray
        helper.make_node("Sub", ["D", "offL"], ["DoL"]),
        helper.make_node("Abs", ["DoL"], ["aDoL"]),
        helper.make_node("Less", ["aDoL", "fhalf"], ["rayLraw"]),
        helper.make_node("And", ["rayLraw", "gL"], ["rayL"]),

        # AC = rayB | rayR | rayL  (1,1,10,10) bool
        helper.make_node("Or", ["rayB", "rayR"], ["acBR"]),
        helper.make_node("Or", ["acBR", "rayL"], ["AC"]),
        helper.make_node("Cast", ["AC"], ["ACf"], to=TensorProto.FLOAT16),

        # C scalar = sum_c c * present(c) restricted to non-{0,5} channels
        helper.make_node("ReduceSum", ["input"], ["presF"], axes=[2, 3],
                         keepdims=0),  # (1,10) from FREE input (fp32)
        helper.make_node("Cast", ["presF"], ["pres"], to=TensorProto.FLOAT16),
        helper.make_node("Greater", ["pres", "f0"], ["presb"]),
        helper.make_node("Cast", ["presb"], ["presf"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["presf", "m10"], ["vf"]),       # one-hot of C
        helper.make_node("Mul", ["vf", "arange10"], ["cterm"]),  # (1,10)
        helper.make_node("ReduceSum", ["cterm"], ["Cval"], axes=[1],
                         keepdims=1),  # (1,1) scalar color C
        helper.make_node("Reshape", ["Cval", "vshape"], ["Cval4"]),  # (1,1,1,1)

        # color grid G10 = C * AC (1,1,10,10) fp16 -> uint8
        helper.make_node("Mul", ["ACf", "Cval4"], ["G10"]),       # (1,1,10,10)
        helper.make_node("Cast", ["G10"], ["G10u"], to=TensorProto.UINT8),
        # pad to (1,1,30,30) with sentinel 100 (out of [0,9] -> no channel fires)
        helper.make_node("Pad", ["G10u", "pads", "u100"], ["G30u"]),
        # one-hot via Equal -> (1,10,30,30) bool == graph output (FREE)
        helper.make_node("Equal", ["G30u", "rngu"], ["output"]),
    ]
    init.append(numpy_helper.from_array(
        np.array([1, 1, 1, 1], np.int64), "vshape"))

    graph = helper.make_graph(
        nodes, "t260_diag_rays",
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
