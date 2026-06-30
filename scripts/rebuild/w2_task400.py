#!/usr/bin/env python3
"""Task 400 minimal rebuild: mirror-recover a 5x5 occluded block (family=crop).

Rule (verified 266/266 in numpy):
  Input is a 24x24 grid that is mirror-symmetric about both axes, with one 5x5
  block of color 1 (the occluder). The 5x5 output is the original content under
  the block, recovered by reflection. The block top-left is (r0,c0) (argmax of
  the channel-1 row/col sums). Use the HORIZONTAL mirror by default; when the
  horizontal mirror region overlaps the block (c0 in {8,9,10,11} <=> 7<c0<12)
  fall back to the VERTICAL mirror. Closed form with s = (7<c0<12):
      idx_r[k] = (r0+k) + s*(23 - 2*(r0+k))            k=0..4
      idx_c[k] = (23-(c0+k)) + s*((c0+k) - (23-(c0+k)))
      out[k,l] = input[idx_r[k], idx_c[l]]
  (s=0 -> rows r0..r0+4, cols 23-c0 down to 19-c0 = horizontal mirror;
   s=1 -> rows 23-r0 down to 19-r0, cols c0..c0+4 = vertical mirror.)

Graph (opset 12), int64 index arithmetic, gather-gather-pad:
  ch1   = Slice(input, ch 1:2)                 (1,1,30,30) f32  (only counts g1/g2)
  rsum  = ReduceSum(ch1, axes=[0,1,3])         (30,) f32
  csum  = ReduceSum(ch1, axes=[0,1,2])         (30,) f32
  r0    = ArgMax(rsum)                          () int64
  c0    = ArgMax(csum)                          () int64
  s     = Cast(And(Greater(c0,7), Less(c0,12))) () int64
  r0k   = Add(r0,k); c0k = Add(c0,k)            (5,) int64
  hc    = Sub(23, c0k)                          (5,) int64 horizontal cols
  tr    = Sub(23, Mul(2,r0k))                   (5,) int64
  idx_r = Add(r0k, Mul(s,tr))                   (5,) int64
  idx_c = Add(hc,  Mul(s, Sub(c0k,hc)))         (5,) int64
  g1    = Gather(input, idx_r, axis=2)          (1,10,5,30) f32   6000 B
  g2    = Gather(g1,    idx_c, axis=3)          (1,10,5,5)  f32   1000 B
  g2b   = Greater(g2, 0)                         (1,10,5,5) bool    250 B
  out   = Pad(g2b, [0,0,0,0,0,0,25,25], False)  (1,10,30,30) bool (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task400.onnx"
TASK = 400


def build():
    i64 = lambda a, n: numpy_helper.from_array(np.array(a, np.int64), n)
    init = [
        i64([1], "s_one"), i64([2], "e_two"), i64([0], "ax0"),     # slice ch 1:2
        i64(list(range(5)), "k"),
        i64(23, "c23"), i64(2, "two"),
        i64(7, "seven"), i64(12, "twelve"),
        i64([0, 0, 0, 0, 0, 0, 25, 25], "pads"),
        numpy_helper.from_array(np.array(0.0, np.float32), "padv"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["rp"], axes=[0, 3], keepdims=0),
        helper.make_node("ReduceSum", ["input"], ["cp"], axes=[0, 2], keepdims=0),
        helper.make_node("Slice", ["rp", "s_one", "e_two", "ax0"], ["r1"]),
        helper.make_node("Slice", ["cp", "s_one", "e_two", "ax0"], ["c1"]),
        helper.make_node("ArgMax", ["r1"], ["r0"], axis=1, keepdims=0),
        helper.make_node("ArgMax", ["c1"], ["c0"], axis=1, keepdims=0),
        helper.make_node("Greater", ["c0", "seven"], ["gt7"]),
        helper.make_node("Less", ["c0", "twelve"], ["lt12"]),
        helper.make_node("And", ["gt7", "lt12"], ["sb"]),
        helper.make_node("Cast", ["sb"], ["s"], to=TensorProto.INT64),
        helper.make_node("Add", ["r0", "k"], ["r0k"]),
        helper.make_node("Add", ["c0", "k"], ["c0k"]),
        helper.make_node("Sub", ["c23", "c0k"], ["hc"]),
        helper.make_node("Mul", ["two", "r0k"], ["tr0"]),
        helper.make_node("Sub", ["c23", "tr0"], ["tr"]),
        helper.make_node("Mul", ["s", "tr"], ["str"]),
        helper.make_node("Add", ["r0k", "str"], ["idx_r"]),
        helper.make_node("Sub", ["c0k", "hc"], ["vc"]),
        helper.make_node("Mul", ["s", "vc"], ["svc"]),
        helper.make_node("Add", ["hc", "svc"], ["idx_c"]),
        helper.make_node("Gather", ["input", "idx_r"], ["g1"], axis=2),
        helper.make_node("Gather", ["g1", "idx_c"], ["g2"], axis=3),
        helper.make_node("Pad", ["g2", "pads", "padv"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t400_mirror_recover",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
