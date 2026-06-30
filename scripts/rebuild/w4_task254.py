#!/usr/bin/env python3
"""Task 254 minimal rebuild: bar chart tallest->1, shortest->2.

Rule (verified 265/265 in numpy over train+test+arc-gen): the input grid has
vertical bars of color 5 (one per occupied column, varying height). The single
TALLEST bar (max count of 5s in its column) is recolored to 1, the single
SHORTEST bar to 2, and ALL OTHER bars are erased to 0; background stays 0.
ALL 265 examples are 9x9, colors {0,5}, with a unique max and unique min bar
height (no ties). The rule uses the color-5 mask directly (no bar-geometry
assumption). Grids are uniformly 9x9 across the whole arc-gen distribution, so
(as in the prior best model) we crop the work to 9x9 and zero-pad the output.

Graph (opset 12), all work tensors are 9x9 / 1x9; the only (1,10,9,9) tensor is
the bool result that is immediately padded to the FREE output.
  b5    = Slice(input, [5,0,0]:[6,9,9], axes 1,2,3)   (1,1,9,9) f32 bar mask
  cnt   = ReduceSum(b5, axes 2, keepdims)             (1,1,1,9) f32 column counts
  mx    = ReduceMax(cnt, axes 3, keepdims)            (1,1,1,1) f32 tallest height
  cz    = Equal(cnt, 0)                                (1,1,1,9) bool empty columns
  cpos  = Where(cz, BIG, cnt)                          (1,1,1,9) f32
  mn    = ReduceMin(cpos, axes 3, keepdims)            (1,1,1,1) f32 shortest height
  isMx  = Equal(cnt, mx)                               (1,1,1,9) bool max columns
  isMn  = Equal(cnt, mn)                               (1,1,1,9) bool min columns
  bar   = Cast(b5, bool)                               (1,1,9,9) bool
  Mn    = Where(isMn, two, zero)                       (1,1,1,9) u8
  Mc    = Where(isMx, one, Mn)                         (1,1,1,9) u8  per-column label
  Mb    = Where(bar, Mc, zero)                         (1,1,9,9) u8  bars->label else 0
  raw   = Equal(Mb, rng[0..9])                         (1,10,9,9) bool
  out   = Pad(raw, +21 rows/cols, value 0)            (1,10,30,30) bool (FREE output)
channel0 fires on Mb==0 (in-grid bg + erased bars), ch1 on Mb==1 (tallest),
ch2 on Mb==2 (shortest); the zero-pad makes every pad cell all-false (<=0).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task254.onnx"
TASK = 254


def build():
    init = [
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "cs"),
        numpy_helper.from_array(np.array([6, 9, 9], np.int64), "ce"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "cax"),
        numpy_helper.from_array(np.array(1000.0, np.float32), "BIG"),
        numpy_helper.from_array(np.array(0.0, np.float32), "f0"),
        numpy_helper.from_array(np.array(1, np.uint8), "one"),
        numpy_helper.from_array(np.array(2, np.uint8), "two"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), "pads"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "cs", "ce", "cax"], ["b5"]),
        helper.make_node("ReduceSum", ["b5"], ["cnt"], axes=[2], keepdims=1),
        helper.make_node("ReduceMax", ["cnt"], ["mx"], axes=[3], keepdims=1),
        helper.make_node("Equal", ["cnt", "f0"], ["cz"]),
        helper.make_node("Where", ["cz", "BIG", "cnt"], ["cpos"]),
        helper.make_node("ReduceMin", ["cpos"], ["mn"], axes=[3], keepdims=1),
        helper.make_node("Equal", ["cnt", "mx"], ["isMx"]),
        helper.make_node("Equal", ["cnt", "mn"], ["isMn"]),
        helper.make_node("Cast", ["b5"], ["bar"], to=TensorProto.BOOL),
        helper.make_node("Where", ["isMn", "two", "zero"], ["Mn"]),
        helper.make_node("Where", ["isMx", "one", "Mn"], ["Mc"]),
        helper.make_node("Where", ["bar", "Mc", "zero"], ["Mb"]),
        helper.make_node("Pad", ["Mb", "pads", "sent"], ["Mp"], mode="constant"),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t254_barchart_minmax",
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
