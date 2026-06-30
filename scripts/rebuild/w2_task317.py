#!/usr/bin/env python
"""task317 minimal ONNX rebuild (cost 747 mem+params, beats current 900).

Rule (VERIFIED exact on all 265 examples, numpy + onnxruntime):
  Input is always 9x9, colors in {0,5}, viewed as a 3x3 grid of 3x3 blocks.
  A block becomes ALL 1s if it contains at least one 5, else ALL 0s.
  Output is 9x9, colors in {0,1}.

Graph (opset 12), 5 nodes, mem=702 B, params=45  ->  cost 747 (was 900):
  s5  = Slice(input, ch5, rows0:9, cols0:9)         (1,1,9,9) f32  324 B
        # the color-5 indicator plane over the 9x9 grid
  p   = Conv(s5, ones(1,1,3,3), stride3, bias=-0.5)  (1,1,3,3) f32   36 B
        # per-block: count_of_5 - 0.5  ->  has5 block >= 0.5, empty block = -0.5
  pf  = Cast(p -> fp16)                              (1,1,3,3) f16   18 B
  ct  = ConvTranspose(pf, W2(1,2,3,3), stride3)      (1,2,9,9) f16  324 B
        # upsample each block value into its 3x3 cells, split into 2 channels:
        #   ch0 weight = -1  ->  empty cell = +0.5 (>0), has5 cell = -0.5 (<=0)
        #   ch1 weight = +1  ->  has5  cell = +0.5 (>0), empty cell = -0.5 (<=0)
  out = Pad(ct, [0,0,0,0, 0,8,21,21], value=0)       (1,10,30,30)  FREE
        # pad 8 channels + the 21x21 pad-region with 0 (<=0): channels 2-9 and
        # every cell outside the 9x9 grid stay <=0, as required.
Output dtype fp16 is free (output tensor not counted); harness thresholds >0.0
so exactly ch0 fires on empty cells and ch1 on has-5 cells inside the grid.
"""
import sys
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task317.onnx"
TASK = 317


def build():
    W1 = np.ones((1, 1, 3, 3), np.float32)        # 3x3 sum over the ch5 plane
    b1 = np.array([-0.5], np.float32)             # threshold: has5 -> +, empty -> -
    W2 = np.zeros((1, 2, 3, 3), np.float16)       # split block value into 2 chans
    W2[0, 0] = -1.0                               # ch0 fires on EMPTY cells
    W2[0, 1] = 1.0                                # ch1 fires on HAS-5 cells
    init = [
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([6, 9, 9], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(W1, "W1"),
        numpy_helper.from_array(b1, "b1"),
        numpy_helper.from_array(W2, "W2"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 8, 21, 21], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["s5"]),
        helper.make_node("Conv", ["s5", "W1", "b1"], ["p"],
                         strides=[3, 3], kernel_shape=[3, 3]),
        helper.make_node("Cast", ["p"], ["pf"], to=TensorProto.FLOAT16),
        helper.make_node("ConvTranspose", ["pf", "W2"], ["ct"],
                         strides=[3, 3], kernel_shape=[3, 3]),
        helper.make_node("Pad", ["ct", "pads"], ["output"], mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "task317",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16,
                                       [1, 10, 30, 30])],
        init)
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

    def transform(g):
        g = np.array(g)
        out = np.zeros_like(g)
        for bi in range(3):
            for bj in range(3):
                if (g[bi * 3:bi * 3 + 3, bj * 3:bj * 3 + 3] == 5).any():
                    out[bi * 3:bi * 3 + 3, bj * 3:bj * 3 + 3] = 1
        return out

    bad = 0
    tot = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            tot += 1
            if not np.array_equal(transform(ex["input"]),
                                  np.array(ex["output"])):
                bad += 1
    print(f"numpy rule: {tot - bad}/{tot} exact")
    return bad == 0


def main():
    assert verify_numpy(), "numpy rule failed"
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"score_model: wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    assert wrong == 0, "model not exact"
    assert cost is not None and cost < 900, "not smaller than baseline"


if __name__ == "__main__":
    main()
