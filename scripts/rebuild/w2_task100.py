#!/usr/bin/env python3
"""Task 100 minimal rebuild: two hollow rectangles, output 2x2 of the
color with the LARGER bounding-box area.

Rule (verified 266/266 in numpy): the input has exactly two nonzero colors,
each forming a (contiguous) hollow rectangle. The output is a 2x2 block filled
with the color whose bounding-box AREA (height*width) is larger. Because each
rectangle is contiguous, bbox-area == (#present rows) * (#present cols), which
is far cheaper to compute from the one-hot input than min/max indices. No ties
occur across all examples, so the winner is a strict argmax.

Graph (opset 12):
  rmax = ReduceMax(input, axes=[3])            (1,10,30,1) f32  rows that fire
  nr   = ReduceSum(rmax, axes=[2])             (1,10,1,1)  f32  #present rows
  cmax = ReduceMax(input, axes=[2])            (1,10,1,30) f32  cols that fire
  nc   = ReduceSum(cmax, axes=[3])             (1,10,1,1)  f32  #present cols
  area = Mul(nr, nc)                           (1,10,1,1)  f32  bbox area
  ar0  = Mul(area, chmask)                     (1,10,1,1)  f32  zero channel 0
  mx   = ReduceMax(ar0, axes=[1])              (1,1,1,1)   f32  max area
  win  = Equal(ar0, mx)                        (1,10,1,1)  bool winner channel
  wf   = Cast(win -> f32)                       (1,10,1,1)  f32
  blk  = Mul(wf, ones2x2)                       (1,10,2,2)  f32  fill 2x2 block
  out  = Pad(blk, [..28,28])                    (1,10,30,30) f32 (FREE output)
chmask zeroes the always-present background channel 0; ones2x2 broadcasts the
winner into a 2x2 block which Pad places top-left, zero everywhere else (the
output is thresholded >0, so the f32 0/1 grid is the answer).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task100.onnx"
TASK = 100


def build():
    chmask = np.ones((1, 10, 1, 1), np.float32)
    chmask[0, 0, 0, 0] = 0.0  # background channel never wins
    ones2x2 = np.ones((1, 1, 2, 2), np.float32)
    pads = np.array([0, 0, 0, 0, 0, 0, 28, 28], np.int64)  # pad H,W to 30

    init = [
        numpy_helper.from_array(chmask, "chmask"),
        numpy_helper.from_array(ones2x2, "ones2x2"),
        numpy_helper.from_array(pads, "pads"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["rmax"], axes=[3], keepdims=1),
        helper.make_node("ReduceSum", ["rmax"], ["nr"], axes=[2], keepdims=1),
        helper.make_node("ReduceMax", ["input"], ["cmax"], axes=[2], keepdims=1),
        helper.make_node("ReduceSum", ["cmax"], ["nc"], axes=[3], keepdims=1),
        helper.make_node("Mul", ["nr", "nc"], ["area"]),
        helper.make_node("Mul", ["area", "chmask"], ["ar0"]),
        helper.make_node("ReduceMax", ["ar0"], ["mx"], axes=[1], keepdims=1),
        helper.make_node("Equal", ["ar0", "mx"], ["win"]),
        helper.make_node("Cast", ["win"], ["wf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["wf", "ones2x2"], ["blk"]),
        helper.make_node("Pad", ["blk", "pads"], ["output"], mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t100_bbox_area",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK}.json"))
    bad = 0
    n = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            n += 1
            inp = np.array(ex["input"])
            H, W = inp.shape
            x = np.zeros((1, 10, 30, 30), np.float32)
            for r in range(H):
                for c in range(W):
                    x[0, inp[r, c], r, c] = 1.0
            rmax = x.max(axis=3, keepdims=True)
            nr = rmax.sum(axis=2, keepdims=True)
            cmax = x.max(axis=2, keepdims=True)
            nc = cmax.sum(axis=3, keepdims=True)
            area = nr * nc
            chmask = np.ones((1, 10, 1, 1), np.float32)
            chmask[0, 0, 0, 0] = 0.0
            ar0 = area * chmask
            mx = ar0.max(axis=1, keepdims=True)
            win = (ar0 == mx).astype(np.float32)
            blk = win * np.ones((1, 1, 2, 2), np.float32)
            out = np.zeros((1, 10, 30, 30), np.float32)
            out[0, :, :2, :2] = blk[0]
            pred = out > 0
            exp = np.zeros((1, 10, 30, 30), bool)
            og = np.array(ex["output"])
            for r in range(og.shape[0]):
                for c in range(og.shape[1]):
                    exp[0, og[r, c], r, c] = True
            if not np.array_equal(pred, exp):
                bad += 1
    print(f"numpy sim: {bad} wrong of {n}")
    return bad == 0


def main():
    assert verify_numpy(), "numpy simulation failed"
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"score_model: wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")


if __name__ == "__main__":
    main()
