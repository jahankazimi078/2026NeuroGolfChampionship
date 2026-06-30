#!/usr/bin/env python3
"""Task 264 minimal rebuild: scattered 3x3 blocks -> 3x3 meta-grid assembly.

Rule (verified 265/265 in numpy): the input (14-16 sq) holds exactly nine
isolated 3x3 blocks of 5s, each with an off-color marker cluster (color != 0,5).
The sign of the marker centroid offset from the block centre (row, col) picks the
block's slot in a 3x3 meta-grid: slot row I = sign(dy)+1, slot col J = sign(dx)+1.
The nine signs always form a perfect bijection onto the nine slots; output 9x9 =
the blocks assembled into their slots (output always 9x9, fully nonzero 1..9).

Graph (opset 12, ir_version 8). Everything past the first Conv runs in fp16 over
a fixed 16x16 window (values are exact small ints, fp16-exact):
  cg   = Conv1x1(input,[0..9]) -> Slice 16x16 -> Cast f16   value grid (1,1,16,16)
  nz   = Greater(cg,0)                                      nonzero mask
  cnt  = Conv(nz_f16, ones 3x3 valid) ; B = Equal(cnt,9) -> Pad 16  corner mask
  M    = (cg!=5) & nz                                       marker mask
  Sr/Sc= Conv(M, row/col-offset 3x3 kernel) -> Pad 16      marker sign sums
  sgnr = (Sr>0)-(Sr<0) ; sgnc likewise                     in {-1,0,1}
  SEL  = (sgnr==targR)&(sgnc==targC)&B   (9,16,16) f16      per-slot corner one-hot
  RowSel/ColSel = ReduceMax(SEL) over col/row   (9,16)
  P (9,3,16), Q (9,16,3) = shifts of RowSel/ColSel by 0,1,2 (pad-left+slice)
  placed = (P @ cg16) @ Q   (9,3,3)                         each slot's 3x3 contents
  out9   = Reshape/Transpose/Reshape -> (9,9)
  one-hot= Equal(out9, [0..9] (10,1,1)) -> (10,9,9) bool -> Unsqueeze -> Pad 30x30
The padded one-hot (1,10,30,30) bool is the graph output (FREE); pad region False.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task264.onnx"
TASK = 264
N = 16
F16 = TensorProto.FLOAT16


def f16(a):
    return a.astype(np.float16)


def build():
    wch = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    ones3 = np.ones((1, 1, 3, 3), np.float16)
    Kr = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
                  np.float16).reshape(1, 1, 3, 3)
    Kc = Kr.transpose(0, 1, 3, 2).copy()
    targ9 = f16(np.arange(9).reshape(9, 1, 1))

    init = [
        numpy_helper.from_array(wch, "wch"),
        numpy_helper.from_array(ones3, "ones3"),
        numpy_helper.from_array(Kr, "Kr"),
        numpy_helper.from_array(Kc, "Kc"),
        numpy_helper.from_array(f16(np.array([5.0])), "five"),
        numpy_helper.from_array(f16(np.array([0.0])), "zero"),
        numpy_helper.from_array(f16(np.array([9.0])), "nine"),
        numpy_helper.from_array(targ9, "targ9"),
        numpy_helper.from_array(f16(np.array([3.0])), "three"),
        # slotmap = Bf*(3*sgnr + sgnc + 5) - 1  -> folded const "fivec"/"one"
        numpy_helper.from_array(f16(np.array([5.0])), "fivec"),
        numpy_helper.from_array(f16(np.array([1.0])), "one"),
        # Slice helpers for cg crop to 16x16
        numpy_helper.from_array(np.array([0, 0], np.int64), "c0"),
        numpy_helper.from_array(np.array([N, N], np.int64), "cN"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        # Pad (9,14)->(9,16) end of axis1 by 2
        numpy_helper.from_array(np.array([0, 0, 0, 2], np.int64), "pad14"),
        # shift slice (keep first 16 after pad-left) on (9,16)
        numpy_helper.from_array(np.array([0], np.int64), "s0"),
        numpy_helper.from_array(np.array([N], np.int64), "sN"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        # pad-left amounts for shifts on (9,16): pad col-begin by a
        numpy_helper.from_array(np.array([0, 1, 0, 0], np.int64), "pl1"),
        numpy_helper.from_array(np.array([0, 2, 0, 0], np.int64), "pl2"),
        # reshape/transpose targets for final assembly
        numpy_helper.from_array(np.array([3, 3, 3, 3], np.int64), "sh3333"),
        numpy_helper.from_array(np.array([1, 1, 9, 9], np.int64), "sh1199"),
        # final output pad: (1,1,9,9)->(1,1,30,30) bottom/right 21, sentinel
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), "padout"),
        numpy_helper.from_array(f16(np.array(200.0)), "sent"),
        numpy_helper.from_array(f16(np.arange(10).reshape(1, 10, 1, 1)),
                                "rng4"),
    ]

    nodes = [
        # value grid (fp32 conv on free input), crop, then go fp16
        helper.make_node("Conv", ["input", "wch"], ["cg30"]),
        helper.make_node("Slice", ["cg30", "c0", "cN", "ax23"], ["cg32"]),
        helper.make_node("Cast", ["cg32"], ["cg"], to=F16),
        # nonzero mask
        helper.make_node("Greater", ["cg", "zero"], ["nzb"]),
        helper.make_node("Cast", ["nzb"], ["nz"], to=F16),
        # block-corner count
        # block-corner mask (1,1,14,14) -> float (1,14,14)
        helper.make_node("Conv", ["nz", "ones3"], ["cnt"]),
        helper.make_node("Equal", ["cnt", "nine"], ["Bb4"]),
        helper.make_node("Cast", ["Bb4"], ["Bf4"], to=F16),
        helper.make_node("Squeeze", ["Bf4"], ["Bf"], axes=[0]),   # (1,14,14)
        # marker mask: (cg != 5) & nz
        helper.make_node("Equal", ["cg", "five"], ["is5"]),
        helper.make_node("Not", ["is5"], ["not5"]),
        helper.make_node("And", ["not5", "nzb"], ["Mb"]),
        helper.make_node("Cast", ["Mb"], ["M"], to=F16),
        # marker centroid offset sums (1,1,14,14)
        helper.make_node("Conv", ["M", "Kr"], ["Sr4"]),
        helper.make_node("Conv", ["M", "Kc"], ["Sc4"]),
        # signs in {-1,0,1}
        helper.make_node("Greater", ["Sr4", "zero"], ["Srp"]),
        helper.make_node("Less", ["Sr4", "zero"], ["Srn"]),
        helper.make_node("Cast", ["Srp"], ["Srpf"], to=F16),
        helper.make_node("Cast", ["Srn"], ["Srnf"], to=F16),
        helper.make_node("Sub", ["Srpf", "Srnf"], ["sgnr4"]),
        helper.make_node("Greater", ["Sc4", "zero"], ["Scp"]),
        helper.make_node("Less", ["Sc4", "zero"], ["Scn"]),
        helper.make_node("Cast", ["Scp"], ["Scpf"], to=F16),
        helper.make_node("Cast", ["Scn"], ["Scnf"], to=F16),
        helper.make_node("Sub", ["Scpf", "Scnf"], ["sgnc4"]),
        # squeeze leading conv channel -> (1,14,14)
        helper.make_node("Squeeze", ["sgnr4"], ["sgnr"], axes=[0]),
        helper.make_node("Squeeze", ["sgnc4"], ["sgnc"], axes=[0]),
        # slotmap = Bf*(3*sgnr + sgnc + 5) - 1  in {-1, 0..8}  (1,14,14)
        helper.make_node("Mul", ["sgnr", "three"], ["sgnr3"]),
        helper.make_node("Add", ["sgnr3", "sgnc"], ["sm1"]),
        helper.make_node("Add", ["sm1", "fivec"], ["sm2"]),
        helper.make_node("Mul", ["sm2", "Bf"], ["sm3"]),
        helper.make_node("Sub", ["sm3", "one"], ["slotmap"]),
        # per-slot corner one-hot (9,14,14) bool via single Equal
        helper.make_node("Equal", ["slotmap", "targ9"], ["SELb"]),
        helper.make_node("Cast", ["SELb"], ["SEL"], to=TensorProto.INT8),
        # RowSel (9,14), ColSel (9,14) -> pad to (9,16), then fp16 for matmul
        helper.make_node("ReduceMax", ["SEL"], ["RowSeli"],
                         axes=[2], keepdims=0),
        helper.make_node("ReduceMax", ["SEL"], ["ColSeli"],
                         axes=[1], keepdims=0),
        helper.make_node("Cast", ["RowSeli"], ["RowSel14"], to=F16),
        helper.make_node("Cast", ["ColSeli"], ["ColSel14"], to=F16),
        helper.make_node("Pad", ["RowSel14", "pad14"], ["RowSel"]),
        helper.make_node("Pad", ["ColSel14", "pad14"], ["ColSel"]),
        # P (9,3,16): shifts of RowSel by 0,1,2 along axis1
        helper.make_node("Unsqueeze", ["RowSel"], ["R0"], axes=[1]),
        helper.make_node("Pad", ["RowSel", "pl1"], ["Rp1"]),
        helper.make_node("Slice", ["Rp1", "s0", "sN", "ax1"], ["Rs1"]),
        helper.make_node("Unsqueeze", ["Rs1"], ["R1"], axes=[1]),
        helper.make_node("Pad", ["RowSel", "pl2"], ["Rp2"]),
        helper.make_node("Slice", ["Rp2", "s0", "sN", "ax1"], ["Rs2"]),
        helper.make_node("Unsqueeze", ["Rs2"], ["R2"], axes=[1]),
        helper.make_node("Concat", ["R0", "R1", "R2"], ["P"], axis=1),
        # Q (9,16,3): shifts of ColSel by 0,1,2 along axis1, stacked on axis2
        helper.make_node("Unsqueeze", ["ColSel"], ["C0"], axes=[2]),
        helper.make_node("Pad", ["ColSel", "pl1"], ["Cp1"]),
        helper.make_node("Slice", ["Cp1", "s0", "sN", "ax1"], ["Cs1"]),
        helper.make_node("Unsqueeze", ["Cs1"], ["C1"], axes=[2]),
        helper.make_node("Pad", ["ColSel", "pl2"], ["Cp2"]),
        helper.make_node("Slice", ["Cp2", "s0", "sN", "ax1"], ["Cs2"]),
        helper.make_node("Unsqueeze", ["Cs2"], ["C2"], axes=[2]),
        helper.make_node("Concat", ["C0", "C1", "C2"], ["Q"], axis=2),
        # placed = (P @ cg16) @ Q
        helper.make_node("Squeeze", ["cg"], ["cg16"], axes=[0, 1]),
        helper.make_node("MatMul", ["P", "cg16"], ["tmp"]),      # (9,3,16)
        helper.make_node("MatMul", ["tmp", "Q"], ["placed"]),    # (9,3,3)
        # assemble 9x9
        helper.make_node("Reshape", ["placed", "sh3333"], ["p3333"]),
        helper.make_node("Transpose", ["p3333"], ["pT"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["pT", "sh1199"], ["out9"]),  # (1,1,9,9)
        # pad value grid to (1,1,30,30) with sentinel, then one-hot via Equal
        helper.make_node("Pad", ["out9", "padout", "sent"], ["outpad"]),
        helper.make_node("Equal", ["outpad", "rng4"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t264_assemble",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
