#!/usr/bin/env python3
"""Task 237 minimal rebuild: per-row L-stroke + last-column carry-down.

Rule (verified 266/266 in numpy via the harness conversion): each row has at
most one colored cell at column c0 with color v. Output paints that row from
column c0 to the grid's right edge with v (horizontal stroke). In addition, the
grid's LAST column carries the color downward: every cell of the last column
takes the color of the nearest colored row at-or-above it. Background cells stay
0; cells outside the grid stay empty.

Every example grid (train + test + all 261 arc-gen) is at most 9x9, so the graph
crops the input to a 9x9 window and works there (matching the prior model's 9x9
footprint), then zero-pads the bool output back to 30x30. Numeric grid tensors
are float16 (all values exact). The carry-down is computed on tiny (1,9) row
vectors via a log-step cummax over an encoded (row*10 + color) value, so it
needs no 9x9 helper tensors. Output is an integer color-map M (sentinel 99
outside the grid) compared via Equal to the channel range [0..9] -> bool, then
padded to 30x30 (the 'output' tensor is free).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task237.onnx"
TASK = 237
F16 = TensorProto.FLOAT16
N = 9


def f16(a):
    return a.astype(np.float16)


def build():
    KW = f16(np.arange(10).reshape(1, 10, 1))
    COL3 = f16(np.arange(N).reshape(1, 1, N))
    IDXW = f16((np.arange(N) + 1).reshape(1, N) * 10)

    init = [
        numpy_helper.from_array(KW, "KW"),
        numpy_helper.from_array(COL3, "COL3"),
        numpy_helper.from_array(IDXW, "IDXW"),
        numpy_helper.from_array(f16(np.arange(10).reshape(1, 10, 1, 1)), "RANGE"),
        numpy_helper.from_array(f16(np.array(0.0)), "zeroH"),
        numpy_helper.from_array(f16(np.array(1.0)), "oneH"),
        numpy_helper.from_array(f16(np.array(99.0)), "sent"),
        numpy_helper.from_array(f16(np.array(0.1)), "tenth"),
        numpy_helper.from_array(f16(np.array(10.0)), "ten"),
        numpy_helper.from_array(np.array([0], np.int64), "z0"),
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([N], np.int64), "eN"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "z00"),
        numpy_helper.from_array(np.array([N, N], np.int64), "eNN"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        # pad color-map (1,1,N,N) -> (1,1,30,30) on H and W ends with sentinel
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "padOut"),
    ]

    nodes = [
        # crop input to a 9x9 window (both spatial axes in one Slice)
        helper.make_node("Slice", ["input", "z00", "eNN", "ax23"], ["x"]),
        # in-grid mask
        helper.make_node("ReduceMax", ["x"], ["presF"], axes=[1], keepdims=0),
        helper.make_node("Cast", ["presF"], ["presH"], to=F16),
        # per-row color
        helper.make_node("ReduceMax", ["x"], ["rowpresF"], axes=[3], keepdims=0),
        helper.make_node("Cast", ["rowpresF"], ["rowpres"], to=F16),
        helper.make_node("Mul", ["rowpres", "KW"], ["rcw"]),
        helper.make_node("ReduceSum", ["rcw"], ["rowcol"], axes=[1], keepdims=0),
        helper.make_node("Greater", ["rowcol", "zeroH"], ["haspres"]),
        helper.make_node("Cast", ["haspres"], ["haspresf"], to=F16),
        # colored-cell mask + its column (bg0 is 1 at all grid cells but the cell)
        helper.make_node("Slice", ["x", "z0", "s1", "ax1"], ["bg0c"]),
        helper.make_node("Cast", ["bg0c"], ["bg0cH"], to=F16),
        helper.make_node("ReduceSum", ["bg0cH"], ["bg0"], axes=[1], keepdims=0),
        helper.make_node("Sub", ["presH", "bg0"], ["cellcol"]),
        helper.make_node("Mul", ["cellcol", "COL3"], ["cw"]),
        helper.make_node("ReduceSum", ["cw"], ["c0r"], axes=[2], keepdims=0),
        helper.make_node("Where", ["haspres", "c0r", "sent"], ["startcol"]),
        # horizontal stroke
        helper.make_node("Unsqueeze", ["startcol"], ["startcolU"], axes=[2]),
        helper.make_node("GreaterOrEqual", ["COL3", "startcolU"], ["hmask"]),
        helper.make_node("Unsqueeze", ["rowcol"], ["rowcolU"], axes=[2]),
        helper.make_node("Where", ["hmask", "rowcolU", "zeroH"], ["Hcolor"]),
        # carry color: vector-only cummax of encoded (r+1)*10 + color
        helper.make_node("Mul", ["haspresf", "IDXW"], ["rw"]),
        helper.make_node("Add", ["rw", "rowcol"], ["encr"]),
        helper.make_node("Mul", ["haspresf", "encr"], ["enc"]),
    ]

    prev = "enc"
    extra_init = []
    for i, s in enumerate([1, 2, 4, 8]):  # cummax over length-9 vector
        padname = f"padS{s}"
        extra_init.append(
            numpy_helper.from_array(np.array([0, s, 0, 0], np.int64), padname))
        nodes.append(helper.make_node("Pad", [prev, padname], [f"pad{i}"]))
        nodes.append(helper.make_node("Slice", [f"pad{i}", "z0", "eN", "ax1"],
                                      [f"sh{i}"]))
        nodes.append(helper.make_node("Max", [prev, f"sh{i}"], [f"cmm{i+1}"]))
        prev = f"cmm{i+1}"
    init.extend(extra_init)

    nodes.extend([
        # decode carry color = enc mod 10
        helper.make_node("Mul", [prev, "tenth"], ["encd"]),
        helper.make_node("Floor", ["encd"], ["encf"]),
        helper.make_node("Mul", ["encf", "ten"], ["enc10"]),
        helper.make_node("Sub", [prev, "enc10"], ["carry"]),
        helper.make_node("Unsqueeze", ["carry"], ["carryU"], axes=[2]),
        # last-column + outside-grid masks from per-row width
        helper.make_node("ReduceSum", ["presH"], ["rowW"], axes=[2], keepdims=0),
        helper.make_node("Unsqueeze", ["rowW"], ["rowWU"], axes=[2]),
        helper.make_node("Sub", ["rowWU", "oneH"], ["rowWm1U"]),
        helper.make_node("Equal", ["COL3", "rowWm1U"], ["lastcol"]),
        helper.make_node("GreaterOrEqual", ["COL3", "rowWU"], ["outside"]),
        # combine
        helper.make_node("Where", ["lastcol", "carryU", "Hcolor"], ["M1"]),
        helper.make_node("Where", ["outside", "sent", "M1"], ["M"]),
        helper.make_node("Unsqueeze", ["M"], ["Mu"], axes=[1]),
        helper.make_node("Pad", ["Mu", "padOut", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "RANGE"], ["output"]),
    ])

    graph = helper.make_graph(
        nodes, "t237_lstroke_carry",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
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
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
