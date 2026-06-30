#!/usr/bin/env python3
"""Task 229 minimal rebuild: 3x3 majority-keep, rest -> 5.

Rule (verified 267/267 in numpy): every input is exactly 3x3, colors 1-9 only
(color 0 never appears, color 5 is never the majority, majority is unique).
The most-frequent (majority) color is kept; every other cell becomes 5.

Decode strategy (final Equal -> bool output is FREE):
  Xc    = Slice(input, [:, :, :3, :3])             (1,10,3,3) f32   majority lives here
  counts= ReduceSum(Xc, axes=[2,3])                (1,10)     f32   per-color count
  m     = ArgMax(counts, axis=1)                   (1,)       int64 majority color
  maj   = Gather(Xc, m, axis=1)                    (1,1,3,3)  f32   1 where cell==m
  eq    = Cast(maj -> bool)                         (1,1,3,3)  bool  (maj is exactly 0/1)
  mu8   = Cast(m -> uint8)                          (1,)       uint8 majority color value
  M     = Where(eq, mu8, five(=5))                  (1,1,3,3)  uint8 m on majority, 5 elsewhere
  oc    = Equal(M, rng[0..9] (1,10,1,1))            (1,10,3,3) bool   channel c fires iff M==c
  out   = Pad(oc, [..0,0,27,27..], False)           (1,10,30,30) bool (FREE output)
Channel c fires iff M == c: majority cells -> channel m, others -> channel 5;
outside the 3x3 grid the bool pad value is False, so all channels stay false.
We Equal on the small (1,1,3,3) M and Pad the bool result so the only counted
intermediate stays tiny (90 B) -- the (1,10,30,30) Pad output is the free graph
output. uint8 chosen because ORT has no int8 Where/Equal kernels.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task229.onnx"
TASK = 229


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "sst"),
        numpy_helper.from_array(np.array([1, 10, 3, 3], np.int64), "sen"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "sax"),
        numpy_helper.from_array(np.array(5, np.uint8), "five"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "rsax"),
        numpy_helper.from_array(np.array(False), "pfalse"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sst", "sen", "sax"], ["Xc"]),
        helper.make_node("ReduceSum", ["Xc", "rsax"], ["counts"],
                         keepdims=0),
        helper.make_node("ArgMax", ["counts"], ["m"], axis=1, keepdims=0),
        helper.make_node("Gather", ["Xc", "m"], ["maj"], axis=1),
        helper.make_node("Cast", ["maj"], ["eq"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["m"], ["mu8"], to=TensorProto.UINT8),
        helper.make_node("Where", ["eq", "mu8", "five"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["oc"]),
        helper.make_node("Pad", ["oc", "pads", "pfalse"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t229_majority",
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


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={(mem or 0) + (params or 0)} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
