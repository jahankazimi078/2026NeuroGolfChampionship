#!/usr/bin/env python3
"""Task 184 minimal rebuild: block-grid dominant-color extraction.

Rule (verified 169/169 on all harness-scored examples; the 97 oversized
grids with a side >30 are skipped by the harness): the input is a grid of
colored blocks separated by fully-zero rows/columns. There are 2 or 3
row-groups and 2 or 3 column-groups; each block is a single nonzero color.
The output cell (a,b) is the color of the block at row-group a, col-group b
(grid laid out top-left). First block always starts at (0,0); output colors
are always nonzero.

Graph (opset 12). Per-row / per-col nonzero presence is read with two Convs
(kernels (1,10,1,30) and (1,10,30,1) summing channels 1..9 over the full
width/height). For each input row r, its row-group index rg[r] = (number of
zero->content rising edges up to r) - 1 = CumSum(clip(row_has - shift)) - 1.
One-hot the group index into Ra[a,r] = clip(1-(rg-a)^2)*row_has
(a in 0,1,2), similarly Cb[b,c]. Then out[ch,a,b] = Ra @ input[ch] @ Cb^T
sums the per-channel presence inside block (a,b); >0 exactly for that
block's color. Channel 0 is masked off (no output cell is color 0). Pad the
(1,10,3,3) core to (1,10,30,30) and threshold >0 (free bool output).

Intermediates are tiny: presence/edge vectors are (30,) / (1,30); the two
matmul results are (1,10,3,30) and (1,10,3,3). No large fp32 intermediate.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task184.onnx"
TASK = 184


def build():
    avec = np.arange(3, dtype=np.float32).reshape(3, 1)       # group indices
    chmask = np.array([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1)

    # row-presence conv: kernel (1,10,1,30) sums channels 1..9 over full width
    rowconv = np.zeros((1, 10, 1, 30), np.float32)
    rowconv[0, 1:, 0, :] = 1.0
    # col-presence conv: kernel (1,10,30,1) sums channels 1..9 over full height
    colconv = np.zeros((1, 10, 30, 1), np.float32)
    colconv[0, 1:, :, 0] = 1.0

    init = [
        numpy_helper.from_array(chmask, "chmask"),
        numpy_helper.from_array(rowconv, "rowconv"),
        numpy_helper.from_array(colconv, "colconv"),
        numpy_helper.from_array(avec, "avec"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "sh130"),
        numpy_helper.from_array(np.array([1, 1, 3, 30], np.int64), "shRa"),
        numpy_helper.from_array(np.array([1, 1, 30, 3], np.int64), "shCb"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 27, 27],
                                         np.int64), "pads"),
        numpy_helper.from_array(np.array([[0.0]], np.float32), "z11"),
        numpy_helper.from_array(np.array(1, np.int64), "axis1"),
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([29], np.int64), "i29"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1v"),
    ]

    nodes = [
        # per-row / per-col nonzero-color presence via full-width/height convs
        helper.make_node("Conv", ["input", "rowconv"], ["rowsum"]),
        helper.make_node("Conv", ["input", "colconv"], ["colsum"]),
        helper.make_node("Greater", ["rowsum", "zero"], ["rhb"]),
        helper.make_node("Greater", ["colsum", "zero"], ["chb"]),
        helper.make_node("Cast", ["rhb"], ["rhf"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["chb"], ["chf"], to=TensorProto.FLOAT),
        helper.make_node("Reshape", ["rhf", "sh130"], ["row_has"]),
        helper.make_node("Reshape", ["chf", "sh130"], ["col_has"]),
        # row groups: rg = cumsum(clip(row_has - shift(row_has))) - 1
        helper.make_node("Slice", ["row_has", "i0", "i29", "ax1v"], ["rprev0"]),
        helper.make_node("Concat", ["z11", "rprev0"], ["rprev"], axis=1),
        helper.make_node("Sub", ["row_has", "rprev"], ["rdiff"]),
        helper.make_node("Clip", ["rdiff", "zero", "one"], ["rrise"]),
        helper.make_node("CumSum", ["rrise", "axis1"], ["rcum"]),
        helper.make_node("Sub", ["rcum", "one"], ["rg"]),
        # col groups
        helper.make_node("Slice", ["col_has", "i0", "i29", "ax1v"], ["cprev0"]),
        helper.make_node("Concat", ["z11", "cprev0"], ["cprev"], axis=1),
        helper.make_node("Sub", ["col_has", "cprev"], ["cdiff"]),
        helper.make_node("Clip", ["cdiff", "zero", "one"], ["crise"]),
        helper.make_node("CumSum", ["crise", "axis1"], ["ccum"]),
        helper.make_node("Sub", ["ccum", "one"], ["cg"]),
        # Ra[a,r] = clip(1-(rg-a)^2)*row_has
        helper.make_node("Sub", ["rg", "avec"], ["rd"]),
        helper.make_node("Mul", ["rd", "rd"], ["rd2"]),
        helper.make_node("Sub", ["one", "rd2"], ["r1"]),
        helper.make_node("Clip", ["r1", "zero", "one"], ["rc"]),
        helper.make_node("Mul", ["rc", "row_has"], ["Ra"]),
        helper.make_node("Reshape", ["Ra", "shRa"], ["Ra4"]),
        # Cb[b,c] = clip(1-(cg-b)^2)*col_has
        helper.make_node("Sub", ["cg", "avec"], ["cd"]),
        helper.make_node("Mul", ["cd", "cd"], ["cd2"]),
        helper.make_node("Sub", ["one", "cd2"], ["c1"]),
        helper.make_node("Clip", ["c1", "zero", "one"], ["cc"]),
        helper.make_node("Mul", ["cc", "col_has"], ["Cb"]),
        helper.make_node("Transpose", ["Cb"], ["CbT2"], perm=[1, 0]),
        helper.make_node("Reshape", ["CbT2", "shCb"], ["CbT"]),
        # out[ch,a,b] = Ra @ input[ch] @ Cb^T
        helper.make_node("MatMul", ["Ra4", "input"], ["tmp"]),
        helper.make_node("MatMul", ["tmp", "CbT"], ["core"]),
        helper.make_node("Mul", ["core", "chmask"], ["core0"]),
        helper.make_node("Greater", ["core0", "zero"], ["bcore"]),
        helper.make_node("Cast", ["bcore"], ["ucore"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["ucore", "pads"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t184_block_grid",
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
