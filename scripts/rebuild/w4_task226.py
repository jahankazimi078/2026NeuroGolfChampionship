#!/usr/bin/env python3
"""Task 226 minimal rebuild.

Rule (verified 133/133 in numpy = 3 train + 1 test + 129 arc-gen):
the grid is divided by full lines of color 5 into an RxC lattice of blocks.
Fill the top-left block with 1, the center block with 2, the bottom-right
block with 3; everything else (background 0 and the 5-lines) unchanged.
Input colors are only {0,5}. #separators along each axis is even, so the
center group index = totsep/2 (tested as 2*cum==tot to avoid division).
A non-separator line's group index = exclusive prefix count of separators
before it. TL group=0, BR group=totsep, center group=totsep/2.

All grids are 10x10 (as in the current best model, which also crops to 10x10),
so we compute on a 10x10 fp16 region: tiny row/col vectors give per-line group
membership; outer products form the three block masks; color map
  M = 5*c5 + 1*TL + 2*CE + 3*BR   (1,1,10,10) fp16
is padded to (1,1,30,30) with sentinel 200 (matches no channel), then
  output = Equal(Mp, range(0..9))   (1,10,30,30) bool   (output is FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task226.onnx"
TASK = 226
H = TensorProto.FLOAT16


def build():
    h = lambda a, n: numpy_helper.from_array(np.array(a, np.float16), n)
    i64 = lambda a, n: numpy_helper.from_array(np.array(a, np.int64), n)
    init = [
        # slice input -> channel 5, rows 0:10, cols 0:10  (1,1,10,10)
        i64([5, 0, 0], "s_st"),
        i64([6, 10, 10], "s_en"),
        i64([1, 2, 3], "s_ax"),
        h(10.0, "ten"),
        h(0.0, "zero"),
        h(2.0, "two"),
        h(3.0, "three"),
        h(1.0, "one"),
        i64([2], "ax2"),
        i64([3], "ax3"),
        numpy_helper.from_array(np.array(200, np.uint8), "sent8"),
        i64([0, 0, 0, 0, 0, 0, 20, 20], "pad"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng8"),
    ]

    def line_masks(sumaxis, cumaxis, predaxis, s):
        return [
            helper.make_node("ReduceSum", ["c5", f"ax{sumaxis}"], [f"sm{s}"],
                             keepdims=1),
            helper.make_node("Equal", [f"sm{s}", "ten"], [f"sepb{s}"]),
            helper.make_node("Cast", [f"sepb{s}"], [f"sep{s}"], to=H),
            helper.make_node("CumSum", [f"sep{s}", cumaxis], [f"cum{s}"],
                             exclusive=1),
            helper.make_node("ReduceSum", [f"sep{s}", f"ax{predaxis}"],
                             [f"tot{s}"], keepdims=1),
            helper.make_node("Sub", ["one", f"sep{s}"], [f"nsep{s}"]),
            # group equalities -> fp16, then * nsep (valid = non-separator line)
            helper.make_node("Equal", [f"cum{s}", "zero"], [f"tlb{s}"]),
            helper.make_node("Cast", [f"tlb{s}"], [f"tlf{s}"], to=H),
            helper.make_node("Mul", [f"tlf{s}", f"nsep{s}"], [f"TL{s}"]),
            helper.make_node("Equal", [f"cum{s}", f"tot{s}"], [f"brb{s}"]),
            helper.make_node("Cast", [f"brb{s}"], [f"brf{s}"], to=H),
            helper.make_node("Mul", [f"brf{s}", f"nsep{s}"], [f"BR{s}"]),
            helper.make_node("Mul", [f"cum{s}", "two"], [f"cum2{s}"]),
            helper.make_node("Equal", [f"cum2{s}", f"tot{s}"], [f"ceb{s}"]),
            helper.make_node("Cast", [f"ceb{s}"], [f"cef{s}"], to=H),
            helper.make_node("Mul", [f"cef{s}", f"nsep{s}"], [f"CE{s}"]),
        ]

    nodes = [
        helper.make_node("Slice", ["input", "s_st", "s_en", "s_ax"], ["c5f"]),
        helper.make_node("Cast", ["c5f"], ["c5"], to=H),
    ]
    # row lines: separator test sums c5 over cols (axis 3); cumsum along rows (2)
    nodes += line_masks(3, "ax2", 2, "R")
    # col lines: separator test sums c5 over rows (axis 2); cumsum along cols (3)
    nodes += line_masks(2, "ax3", 3, "C")

    nodes += [
        # pre-weight the tiny col vectors so block colors come out directly
        helper.make_node("Mul", ["CEC", "two"], ["CECw"]),    # center -> 2
        helper.make_node("Mul", ["BRC", "three"], ["BRCw"]),  # bottom-right -> 3
        # outer-product block masks (1,1,10,10), already color-weighted
        helper.make_node("Mul", ["TLR", "TLC"], ["TL"]),      # top-left -> 1
        helper.make_node("Mul", ["BRR", "BRCw"], ["BR"]),
        helper.make_node("Mul", ["CER", "CECw"], ["CE"]),
        # color map M = 5*c5 + TL + CE + BR  (single Sum; c5 repeated x5)
        helper.make_node("Sum", ["c5", "c5", "c5", "c5", "c5",
                                 "TL", "CE", "BR"], ["M"]),
        # cast to uint8, pad to 30x30 with sentinel 200, Equal range -> output
        helper.make_node("Cast", ["M"], ["Mu"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["Mu", "pad", "sent8"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng8"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t226_blocklattice",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} "
          f"points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
