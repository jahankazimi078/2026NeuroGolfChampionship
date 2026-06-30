#!/usr/bin/env python
"""task104: 3x3 -> 9x9.

Rule (verified 7/7 on train+test+arc-gen): the input is always a 3x3 grid with
color 2 at the center (1,1) and an L of three color-3 cells filling one of the
four 2x2 quadrants that include the center. The quadrant is uniquely identified
by which of the four grid CORNER cells (0,0),(0,2),(2,0),(2,2) holds the color-3
(the diagonal tip of the L). For each of the 4 classes the output is a fixed
9x9 pattern of two diagonally-arranged 4x4 blocks of color 3 (rest color 0).
The four corner cells of channel-3 form a one-hot selector over the 4 classes,
so output_map = onehot(4) @ table(4,81) recovers the 9x9 map of {0,3} exactly.

Minimal ONNX (opset 13):
  1. Slice input ch3 corners input[:,3:4,0:3:2,0:3:2] -> (1,1,2,2) fp32
  2. Reshape -> (1,4) fp32  (one-hot class selector, corner order TL,TR,BL,BR)
  3. MatMul (1,4)x(4,81) table -> (1,81) fp32  (values in {0,3})
  4. Reshape -> (1,1,9,9) ; Cast int8
  5. Pad -> (1,1,30,30) int8 with 0
  6. Equal vs CC(10,1,1)=[0..9] -> output (1,10,30,30) bool (FREE)
Channel 0 true where map==0 (incl. all padding), channel 3 true at block cells,
all other channels match nothing.
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = ROOT + "/data/processed/rebuild_w4/task104.onnx"
TASK = 104


def class_masks():
    """Return (4,9,9) {0,1} masks for classes TL,TR,BL,BR (corner with the L tip)."""
    import json
    d = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK}.json"))
    allex = d["train"] + d["test"] + d["arc-gen"]
    table = [None] * 4

    def cls(i):
        m = (i == 3).astype(int)
        v = [m[0, 0], m[0, 2], m[2, 0], m[2, 2]]
        return v.index(1)

    for ex in allex:
        i = np.array(ex["input"])
        o = np.array(ex["output"])
        c = cls(i)
        msk = (o == 3).astype(np.float32)
        if table[c] is None:
            table[c] = msk
        else:
            assert np.array_equal(table[c], msk)
    assert all(t is not None for t in table), "missing class"
    return np.stack(table)  # (4,9,9)


def build():
    masks = class_masks()                 # (4,9,9) in {0,1}
    W = (masks.reshape(4, 81) * 3.0).astype(np.float16)  # (4,81) in {0,3}

    inits = [
        numpy_helper.from_array(np.array([0, 3, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([1, 4, 3, 3], np.int64), "en"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array([2, 2, 2, 2], np.int64), "stp"),
        numpy_helper.from_array(np.array([1, 4], np.int64), "sh4"),
        numpy_helper.from_array(W, "W"),                       # (4,81) fp16
        numpy_helper.from_array(np.array([1, 1, 9, 9], np.int64), "sh9"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), "PD"),  # pad H,W to 30
        numpy_helper.from_array(np.array(99, np.int8), "SENT"),  # pad sentinel
        numpy_helper.from_array(
            np.arange(10, dtype=np.int8).reshape(10, 1, 1), "CC"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax", "stp"], ["cor"]),
        helper.make_node("Reshape", ["cor", "sh4"], ["sel0"]),
        helper.make_node("Cast", ["sel0"], ["sel"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["sel", "W"], ["mm"]),       # (1,81) fp16
        helper.make_node("Cast", ["mm"], ["mm8"], to=TensorProto.INT8),  # (1,81)
        helper.make_node("Reshape", ["mm8", "sh9"], ["m8"]),    # (1,1,9,9) int8
        helper.make_node("Pad", ["m8", "PD", "SENT"], ["mp"]),  # (1,1,30,30)
        helper.make_node("Equal", ["mp", "CC"], ["output"]),    # (1,10,30,30)
    ]
    graph = helper.make_graph(
        nodes, "t104",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def main():
    build()
    print("saved", OUT)
    sys.path.insert(0, ROOT + "/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} points={points}")


if __name__ == "__main__":
    main()
