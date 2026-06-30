#!/usr/bin/env python3
"""Task 365 minimal rebuild: select the block with the most color-2 cells, crop it.

Rule (verified 266/266 in numpy on train+test+arc-gen):
  The 10x10 input holds 2-3 solid rectangular blocks of nonzero cells
  (colors 1,2,8) separated by zeros. The output is the block (connected
  component) containing the most color-2 cells, cropped to its bounding box
  (no ties occur in any example).

Graph (opset 12, fp16 math, uint8 output -- output tensor is FREE):
  oh    = Slice(input) -> (1,10,10,10) f16              one-hot, 10x10 region
  mask  = 1 - oh[:,0]                                   nonzero mask (1,1,10,10)
  two   = oh[:,2]                                       color-2 mask
  acc   = gated rightward cumsum of `two` (fixpoint, 6 it) -> per-row partial sums
  accd  = gated downward  cumsum of `acc` (fixpoint, 6 it) -> block 2-count at the
          bottom-right anchor of every block
  cnt   = max-propagate(accd) confined to mask (8-nbr, 8 it) -> each block cell
          carries its block's 2-count
  win   = (cnt == max(cnt)) & mask                      winning-block cell mask
  r0,c0 = top-left of winning block (min row/col holding a win cell)
  Pr,Pc = one-hot shift matrices (i+r0 / i+c0)
  shift = Pr @ (oh*win) @ Pc                            block repositioned to (0,0)
  out   = Cast(shift>0) padded to (1,10,30,30) uint8    (FREE output)
Gated cumsum uses constant shift matrices SR (right) / SD (down); the gate
(mask * shifted mask) is 0 across block boundaries so sums never leak between
blocks. All intermediates are fp16/uint8 and at most (1,10,10,10) in size.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task365.onnx"
TASK = 365
N = 10
F16 = TensorProto.FLOAT16
ICH = ICV = 5   # cumsum fixpoint iterations (block dim <= 6 -> 5 steps reach all)
IMP = 5         # max-propagation iterations


def f16(arr):
    return numpy_helper.from_array(np.asarray(arr, np.float16))


def build():
    idx = np.arange(N, dtype=np.float16)
    SR = np.zeros((N, N), np.float16)        # a @ SR  shifts content right by 1
    for i in range(N - 1):
        SR[i, i + 1] = 1
    SD = np.zeros((N, N), np.float16)        # SD @ a  shifts content down by 1
    for i in range(N - 1):
        SD[i + 1, i] = 1

    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "sl_s"),
        numpy_helper.from_array(np.array([9, N, N], np.int64), "sl_e"),   # drop empty channel 9
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_ax"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([0], np.int64), "c0i"),
        numpy_helper.from_array(np.array([1], np.int64), "c1i"),
        numpy_helper.from_array(np.array([2], np.int64), "c2i"),
        numpy_helper.from_array(np.array([3], np.int64), "c3i"),
        f16(SR), f16(SD),
        numpy_helper.from_array(np.array(1, np.float16), "one"),
        numpy_helper.from_array(np.array(100, np.float16), "BIG"),
        numpy_helper.from_array(idx.reshape(1, 1, N), "idx1d"),   # (1,1,10)
        numpy_helper.from_array(idx.reshape(N, 1), "irow"),       # (10,1)
        numpy_helper.from_array(idx.reshape(1, N), "icol"),       # (1,10)
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 1, 20, 20], np.int64), "pad30"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero_u8"),
        numpy_helper.from_array(np.array([1, 1], np.int64), "sc11"),
    ]
    # fix names of SR/SD (f16 helper auto-names) -> assign explicit
    init[8] = numpy_helper.from_array(SR, "SR")
    init[9] = numpy_helper.from_array(SD, "SD")

    n = []
    n.append(helper.make_node("Slice", ["input", "sl_s", "sl_e", "sl_ax"], ["oh32"]))
    n.append(helper.make_node("Cast", ["oh32"], ["oh"], to=F16))             # (1,10,10,10) f16
    n.append(helper.make_node("Slice", ["oh", "c0i", "c1i", "ax1"], ["c0"]))  # channel 0
    n.append(helper.make_node("Sub", ["one", "c0"], ["mask"]))               # (1,1,10,10)
    n.append(helper.make_node("Slice", ["oh", "c2i", "c3i", "ax1"], ["two"]))  # (1,1,10,10)

    # gated rightward cumsum
    n.append(helper.make_node("MatMul", ["mask", "SR"], ["maskR"]))
    n.append(helper.make_node("Mul", ["mask", "maskR"], ["gh"]))
    cur = "two"
    for k in range(ICH):
        n.append(helper.make_node("MatMul", [cur, "SR"], [f"accR{k}"]))
        n.append(helper.make_node("Mul", [f"accR{k}", "gh"], [f"accg{k}"]))
        n.append(helper.make_node("Add", ["two", f"accg{k}"], [f"acc{k}"]))
        cur = f"acc{k}"
    acch = cur
    # gated downward cumsum (base = acch)
    n.append(helper.make_node("MatMul", ["SD", "mask"], ["maskD"]))
    n.append(helper.make_node("Mul", ["mask", "maskD"], ["gv"]))
    cur = acch
    for k in range(ICV):
        n.append(helper.make_node("MatMul", ["SD", cur], [f"accD{k}"]))
        n.append(helper.make_node("Mul", [f"accD{k}", "gv"], [f"accdg{k}"]))
        n.append(helper.make_node("Add", [acch, f"accdg{k}"], [f"accd{k}"]))
        cur = f"accd{k}"
    # max-propagate the anchor count across the block
    for k in range(IMP):
        # MaxPool 3x3 (pads=1) includes the center cell, so it already = max(cur, nbrs)
        n.append(helper.make_node("MaxPool", [cur], [f"mp{k}"],
                                  kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        n.append(helper.make_node("Mul", [f"mp{k}", "mask"], [f"cnt{k}"]))
        cur = f"cnt{k}"
    cnt = cur                                                                # (1,1,10,10)

    n.append(helper.make_node("ReduceMax", [cnt], ["cmax"], keepdims=1))     # (1,1,1,1)
    n.append(helper.make_node("Equal", [cnt, "cmax"], ["eqb"]))             # bool
    n.append(helper.make_node("Cast", ["eqb"], ["eqf"], to=F16))
    n.append(helper.make_node("Mul", ["eqf", "mask"], ["win"]))             # (1,1,10,10)

    # top-left of winning block
    n.append(helper.make_node("ReduceMax", ["win"], ["rowhas"], axes=[3], keepdims=0))  # (1,1,10)
    n.append(helper.make_node("ReduceMax", ["win"], ["colhas"], axes=[2], keepdims=0))  # (1,1,10)
    n.append(helper.make_node("Sub", ["one", "rowhas"], ["nrow"]))
    n.append(helper.make_node("Mul", ["nrow", "BIG"], ["nrowb"]))
    n.append(helper.make_node("Mul", ["idx1d", "rowhas"], ["rowi"]))
    n.append(helper.make_node("Add", ["rowi", "nrowb"], ["rowsc"]))
    n.append(helper.make_node("ReduceMin", ["rowsc"], ["r0"], keepdims=1))   # (1,1,1)
    n.append(helper.make_node("Sub", ["one", "colhas"], ["ncol"]))
    n.append(helper.make_node("Mul", ["ncol", "BIG"], ["ncolb"]))
    n.append(helper.make_node("Mul", ["idx1d", "colhas"], ["coli"]))
    n.append(helper.make_node("Add", ["coli", "ncolb"], ["colsc"]))
    n.append(helper.make_node("ReduceMin", ["colsc"], ["c0r"], keepdims=1))  # (1,1,1)

    # winning block at top-left: zero out non-winning blocks, then dynamic-Slice a
    # fixed (<=6)x(<=6) window anchored at (r0,c0) and pad to (1,10,30,30).
    # build one-hot row/col shift matrices Pr,Pc from r0,c0 (all static shapes)
    n.append(helper.make_node("Reshape", ["r0", "sc11"], ["r0s"]))           # (1,1)
    n.append(helper.make_node("Reshape", ["c0r", "sc11"], ["c0s"]))
    n.append(helper.make_node("Add", ["irow", "r0s"], ["rtar"]))             # (10,1)
    n.append(helper.make_node("Equal", ["icol", "rtar"], ["Prb"]))          # (10,10)
    n.append(helper.make_node("Cast", ["Prb"], ["Pr2"], to=F16))
    n.append(helper.make_node("Reshape", ["Pr2", "shp4m"], ["Pr"]))          # (1,1,10,10)
    n.append(helper.make_node("Add", ["icol", "c0s"], ["ctar"]))            # (1,10)
    n.append(helper.make_node("Equal", ["irow", "ctar"], ["Pcb"]))          # (10,10)
    n.append(helper.make_node("Cast", ["Pcb"], ["Pc2"], to=F16))
    n.append(helper.make_node("Reshape", ["Pc2", "shp4m"], ["Pc"]))          # (1,1,10,10)
    init.append(numpy_helper.from_array(np.array([1, 1, N, N], np.int64), "shp4m"))

    n.append(helper.make_node("Mul", ["oh", "win"], ["content"]))            # (1,10,10,10) 0/1
    n.append(helper.make_node("MatMul", ["Pr", "content"], ["tmp1"]))        # (1,10,10,10)
    n.append(helper.make_node("MatMul", ["tmp1", "Pc"], ["shifted"]))        # (1,10,10,10) exact 0/1
    n.append(helper.make_node("Cast", ["shifted"], ["shu84"], to=TensorProto.UINT8))
    n.append(helper.make_node("Pad", ["shu84", "pad30", "zero_u8"], ["output"]))  # (1,10,30,30) u8

    graph = helper.make_graph(
        n, "t365_block_select",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
