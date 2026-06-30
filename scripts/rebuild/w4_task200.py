#!/usr/bin/env python3
"""Task 200 minimal rebuild: periodic comb pattern, pure horizontal shift.

Rule (verified 84/84 in numpy): input is 10x10 with exactly one nonzero pixel of
color `col` at row 9, column `c`. The output is a fixed structure template (the
c==0 pattern) shifted right by `c`:
  - LINE cells (value col): x even          (x = absx - c, x>=0)
  - FIVE cells (value 5):   (r==0 and x%4==1) or (r==9 and x%4==3)
  - everything else background (0); cells with x<0 are background.
Because the output row equals the template row (the pixel is always at row 9) the
transform is a *pure horizontal shift by c*. So we store the structure template T
once and read it shifted via a Gather along the width axis.

Graph (opset 12). T (1,1,30,31) uint8 codes: 254=line, 5=marker, 0=grid-bg,
255=pad; column 30 is an all-background column used for output columns left of the
anchor (absx<c). Gather T by idx = (absx>=c ? absx-c : 30) -> shifted structure;
then substitute the line placeholder 254 with the runtime color `col`; finally
Equal(channel-index, M) yields the (1,10,30,30) bool output (FREE).

  cc   = ReduceSum(input, axes=[2,3])         (1,10,1,1)  per-channel cell counts
  col  = sum(chan-index where count==1)       scalar -> uint8   (the colored pixel)
  pc   = ReduceSum(input, axes=[2])           (1,10,1,30) per-channel per-column
  fg   = total_per_col - channel0_per_col     (1,1,1,30)  1 at column c, else 0
  c    = sum(fg * column-index)               scalar -> int64
  idx  = where(absx>=c, absx-c, 30)           (30,) int64
  Tsh  = Gather(T, idx, axis=3)               (1,1,30,30) uint8
  M    = where(Tsh==254, col, Tsh)            (1,1,30,30) uint8
  out  = Equal(chanidx, M)                    (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task200.onnx"
TASK = 200


def make_template():
    # cols 0..9: the c==0 pattern; col 10: grid-bg column (0 in rows0-9, 255 pad)
    # used for output columns left of the anchor; col 11: full-sentinel (255) used
    # for output columns >= 10 (always pad). Only these 12 columns are ever
    # gathered, so the template is just 30x12.
    T = np.full((1, 1, 30, 12), 255, np.uint8)
    for r in range(10):
        for x in range(10):
            if x % 2 == 0:
                T[0, 0, r, x] = 254                       # line placeholder
            elif (r == 0 and x % 4 == 1) or (r == 9 and x % 4 == 3):
                T[0, 0, r, x] = 5                          # five marker
            else:
                T[0, 0, r, x] = 0                          # grid background
    T[0, 0, :10, 10] = 0                                  # bg column (left of anchor)
    # col 11 stays all 255 (full sentinel)
    return T


def build():
    absx_i = np.arange(30, dtype=np.int32).reshape(30)
    init = [
        numpy_helper.from_array(make_template(), "T"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(
            1, 10, 1, 1), "chanu"),
        numpy_helper.from_array(np.arange(10, dtype=np.float32).reshape(
            1, 10, 1, 1), "chanf"),
        numpy_helper.from_array(absx_i, "absxi"),
        numpy_helper.from_array(absx_i.astype(np.float32).reshape(1, 1, 1, 30),
                                "absxf"),
        numpy_helper.from_array(np.array(1.0, np.float32), "fone"),
        numpy_helper.from_array(np.array(10, np.int32), "i10c"),
        numpy_helper.from_array(np.array(11, np.int32), "i11c"),
        numpy_helper.from_array(np.array(254, np.uint8), "line_ph"),
        # in-grid column mask (30,) bool: True for output cols 0..9
        numpy_helper.from_array((absx_i < 10), "ingridx"),
        # Conv kernel (out=1,in=10,kh=30,kw=1): 0 weight on channel 0 (background),
        # 1 on channels 1..9 -> per-column foreground count.
        numpy_helper.from_array(
            np.concatenate([np.zeros((1, 1, 30, 1), np.float32),
                            np.ones((1, 9, 30, 1), np.float32)],
                           axis=1), "fgker"),
    ]
    nodes = [
        # --- color of the single colored pixel ---
        helper.make_node("ReduceSum", ["input"], ["cc"],
                         axes=[2, 3], keepdims=1),               # (1,10,1,1)
        helper.make_node("Equal", ["cc", "fone"], ["is1"]),      # count==1
        helper.make_node("Cast", ["is1"], ["is1f"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["is1f", "chanf"], ["colw"]),
        helper.make_node("ReduceSum", ["colw"], ["colf"], keepdims=0),
        helper.make_node("Cast", ["colf"], ["colu"], to=TensorProto.UINT8),
        # --- anchor column c ---
        # Single Conv collapses channels (weight 0 for bg ch0, 1 for ch1-9) AND
        # rows (kernel height 30) -> foreground count per column (1,1,1,30):
        # value 1 at the foreground column c, 0 elsewhere.
        helper.make_node("Conv", ["input", "fgker"], ["fg"]),   # (1,1,1,30)
        helper.make_node("Mul", ["fg", "absxf"], ["fgx"]),      # c at column c
        helper.make_node("ReduceSum", ["fgx"], ["cf"], keepdims=0),  # scalar c
        helper.make_node("Cast", ["cf"], ["ci"], to=TensorProto.INT32),
        # --- shift indices (30,) int32 ---
        #   idx = absx>=10 ? 11 (full pad) : (absx>=c ? absx-c : 10 (bg column))
        helper.make_node("Sub", ["absxi", "ci"], ["xs"]),       # (30,)
        helper.make_node("GreaterOrEqual", ["xs", "z0i"], ["ge"]),
        helper.make_node("Where", ["ge", "xs", "i10c"], ["idx0"]),
        helper.make_node("Where", ["ingridx", "idx0", "i11c"], ["idx"]),
        # --- gather structure; emit channels via a per-channel code LUT ---
        # lut (1,10,1,1): channel k matches code = (k==col ? 254 : k). Tsh codes
        # are {0,5,254,255}; channel 0 matches grid-bg, channel 5 matches markers,
        # channel `col` matches the line placeholder; pad (255) matches nothing.
        helper.make_node("Equal", ["chanu", "colu"], ["iscol"]),
        helper.make_node("Where", ["iscol", "line_ph", "chanu"], ["lut"]),
        helper.make_node("Gather", ["T", "idx"], ["Tsh"], axis=3),  # (1,1,30,30)
        helper.make_node("Equal", ["Tsh", "lut"], ["output"]),
    ]
    # z0i scalar int32 zero for GreaterOrEqual broadcast
    init.append(numpy_helper.from_array(np.array(0, np.int32), "z0i"))

    graph = helper.make_graph(
        nodes, "t200_shift",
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
