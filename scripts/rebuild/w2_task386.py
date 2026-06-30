#!/usr/bin/env python3
"""Task 386 minimal rebuild: NOR of two 4x3 panes -> 3.

Rule (verified 268/268 in numpy): input is always 4x7 = a left 4x3 pane (7s),
a separator column of 1s (col 3), and a right 4x3 pane (5s).  Output is 4x3:
out[r,c] = 3 iff left[r,c]==0 AND right[r,c]==0, else 0.

In one-hot space, left[r,c]==0 <=> ch0[r,c]==1 and right[r,c]==0 <=>
ch0[r,c+4]==1 (c in 0..2).  A width-5 Conv with kernel [1,0,0,0,1] over the
ch0 plane (cols 0..6) yields s[r,c] = ch0[r,c] + ch0[r,c+4] in {0,1,2}; both
zero <=> s==2.  Map s>1.5 -> value 3 else 0, then one-hot via Equal against
channel indices [0,1,2,3], and Pad (channels 4..9 + spatial) to the full grid.
Channel 0 fires on every in-grid background cell (val 0); channel 3 on the NOR
cells (val 3); channels 1,2,4..9 never fire; outside the 4x3 grid all-false.

Graph (opset 13):
  ch0  = Slice(input, ch0, rows0:4, cols0:7)   (1,1,4,7) f32  112 B
  s    = Conv(ch0, [1,0,0,0,1])                 (1,1,4,3) f32   48 B
  b    = Greater(s, 1.5)                        (1,1,4,3) bool  12 B
  M    = Where(b, 3, 0)                         (1,1,4,3) u8    12 B
  E    = Equal(M, [0,1,2,3] (1,4,1,1))          (1,4,4,3) bool  48 B
  out  = Pad(E, ch+spatial, False)              (1,10,30,30) bool  FREE
Cost = 232 mem + ~30 params.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task386.onnx"
TASK = 386


def build():
    W = np.array([1, 0, 0, 0, 1], np.float32).reshape(1, 1, 1, 5)
    init = [
        # Slice ch0 plane, rows 0..3, cols 0..6
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([1, 4, 7], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(np.array(1.5, np.float32), "thr"),
        numpy_helper.from_array(np.array(3, np.uint8), "three"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        numpy_helper.from_array(
            np.array([0, 1, 2, 3], np.uint8).reshape(1, 4, 1, 1), "rng"),
        # Pad: channels front0 back6 (4->10), rows back26 (4->30), cols back27 (3->30)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 6, 26, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(False), "fls"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["ch0"]),
        helper.make_node("Conv", ["ch0", "W"], ["s"], kernel_shape=[1, 5]),
        helper.make_node("Greater", ["s", "thr"], ["b"]),
        helper.make_node("Where", ["b", "three", "zero"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["E"]),
        helper.make_node("Pad", ["E", "pads", "fls"], ["output"], mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t386_nor",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task386.json"))
    bad = total = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            g = np.array(ex["input"])
            left = g[:, 0:3]
            right = g[:, 4:7]
            pred = np.where((left == 0) & (right == 0), 3, 0)
            total += 1
            if not np.array_equal(pred, np.array(ex["output"])):
                bad += 1
    print(f"numpy rule: {total - bad}/{total} exact")
    return bad == 0


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    assert verify_numpy(), "numpy rule failed"
    build()
    verify()
