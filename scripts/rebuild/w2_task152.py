#!/usr/bin/env python3
"""Task 152 minimal rebuild: 3x3 -> 6x6 mirror tiling.

Rule (verified 267/267 in numpy): input is always 3x3 (colors 1-9, no zeros),
output is 6x6 = [[I, fliplr(I)], [flipud(I), flip180(I)]].  Equivalently a single
symmetric Gather on both spatial axes with index vector [0,1,2,2,1,0]:
    out = I[ix, :][:, ix]   with ix = [0,1,2,2,1,0]
reproduces the full 6x6 mirror image (verified exact on all 267 examples).

Beats the current GridSample model (mem 1440 + params 81 = 1521).

Graph (opset 12):
  input (1,10,30,30) f32
   -> Slice  starts=[0,0] ends=[3,3] axes=[2,3]   => s  (1,10,3,3) f32  360 B
   -> Cast   (-> UINT8)                           => b  (1,10,3,3) u8   90 B
   -> Gather b, ix, axis=2                        => g1 (1,10,6,3) u8  180 B
   -> Gather g1, ix, axis=3                       => g2 (1,10,6,6) u8  360 B
   -> Pad    pads=[0,0,0,0,0,0,24,24] value=0     => output (1,10,30,30) u8 (FREE)
mem = 360 + 90 + 180 + 360 = 990 ; params = ix(6)+slice(6)+pad(8)+padval(1) = 21
cost = 1011  (vs 1521).  Output is uint8; harness thresholds >0.0 so uint8 fine
(bool is unsupported by opset-12 Pad; uint8 is same 1-byte itemsize).
The 6x6 image is one-hot (input one-hot, no zero colors), pad region all False.
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task152.onnx"
TASK = 152
IX = [0, 1, 2, 2, 1, 0]


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "en"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array(IX, np.int64), "ix"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 24], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "pv"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["s"]),
        helper.make_node("Cast", ["s"], ["b"], to=TensorProto.UINT8),
        helper.make_node("Gather", ["b", "ix"], ["g1"], axis=2),
        helper.make_node("Gather", ["g1", "ix"], ["g2"], axis=3),
        helper.make_node("Pad", ["g2", "pads", "pv"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t152_mirror_tile",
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


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK:03d}.json"))
    ix = np.array(IX)
    bad = 0
    n = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            a = np.array(ex["input"])
            pred = a[np.ix_(ix, ix)]
            if not np.array_equal(pred, np.array(ex["output"])):
                bad += 1
            n += 1
    print(f"numpy: {n - bad}/{n} exact")
    return bad == 0


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={(mem or 0) + (params or 0)} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    assert verify_numpy(), "numpy rule failed"
    build()
    verify()
