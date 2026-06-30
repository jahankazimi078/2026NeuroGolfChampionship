#!/usr/bin/env python
"""Task 391 minimal ONNX rebuild.

Rule: input is a paired-cell mosaic with one dominant pair-color and exactly 3
anomaly colors. Output is a 3x1 column of the anomaly colors sorted by
occurrence count descending.

Verified invariants (all 267 examples):
  - exactly 4 distinct nonzero colors present (dominant + 3 anomalies)
  - all 4 nonzero counts distinct, and cnt[0] (background) strictly greatest
  - max per-color count 170 (exact in fp16)

Construction ("beat count" trick, no channel-0 masking needed):
  beat[c] = #{j in 0..9 : cnt[j] > cnt[c]}
    -> background 0, dominant 1, anomalies 2/3/4 in rank order, absent 5.
  sel[c, r] = (beat[c] == r + 2) for r = 0..2 -> one-hot (1,10,3,1) bool.
  Pad (bool, opset 13) to (1,10,30,30); final node output is free.

Graph (opset 13):
  cnt  = GlobalAveragePool(input)  (= count/900, order-preserving in f32)
                                                         (1,10,1,1) f32  40 B
  cntT = Transpose(cnt, perm=[0,2,3,1])                  (1,1,1,10) f32  40 B
  G    = Greater(cntT, cnt)   G[c,j] = cnt[j] > cnt[c]   (1,10,1,10) bool 100 B
  Gh   = Cast(G, fp16)                                   (1,10,1,10) f16 200 B
  beat = LpPool(Gh, p=1, kernel=[1,10])  (exact int sum) (1,10,1,1) f16  20 B
  sel  = Equal(beat, [[2],[3],[4]] f16)                  (1,10,3,1) bool 30 B
  out  = Pad(sel, [0,0,0,0,0,0,27,29])                   (1,10,30,30) bool free
Params: targets 3 + pads 8 = 11.  GlobalAveragePool/LpPool/Transpose use only
attributes, which are free in the harness accounting.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT_PATH = ROOT + "/data/processed/rebuild_w1/task391.onnx"
TASK_ID = 391


def build(fp16: bool = True) -> onnx.ModelProto:
    acc = TensorProto.FLOAT16 if fp16 else TensorProto.FLOAT
    acc_np = np.float16 if fp16 else np.float32

    inits = [
        numpy_helper.from_array(np.array([2, 3, 4], acc_np).reshape(1, 1, 3, 1), "tgt"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 29], np.int64), "pads"
        ),
    ]
    nodes = [
        helper.make_node("GlobalAveragePool", ["input"], ["cnt"]),
        helper.make_node("Transpose", ["cnt"], ["cntT"], perm=[0, 2, 3, 1]),
        helper.make_node("Greater", ["cntT", "cnt"], ["G"]),
        helper.make_node("Cast", ["G"], ["Gh"], to=acc),
        helper.make_node("LpPool", ["Gh"], ["beat"], p=1, kernel_shape=[1, 10]),
        helper.make_node("Equal", ["beat", "tgt"], ["sel"]),
        helper.make_node("Pad", ["sel", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "t391",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def main() -> None:
    model = build(fp16=True)
    onnx.save(model, OUT_PATH)

    sys.path.insert(0, ROOT + "/scripts")
    from golf_equiv import score_model

    wrong, mem, params, points = score_model(OUT_PATH, TASK_ID)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    assert wrong == 0, "model is not exact on all examples"


if __name__ == "__main__":
    main()
