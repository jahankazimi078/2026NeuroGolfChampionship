#!/usr/bin/env python3
"""Task 203 minimal rebuild: concentric ring color reversal.

Rule (verified 267/267 in numpy): square grid (even n in 6..18) of concentric
uniform-color square rings; output reverses the ring color order (the cell at
Chebyshev-depth d from the border gets the color of ring R-1-d, R=n/2).

Equivalently out[:, r, c] = in[:, e, e] (diagonal source) where
    e(r,c) = max(ru(r), ru(c)),   ru(i) = max((|2i-(n-1)|-1)/2, 0).
ru is the "reflected ring depth" of a row/col; e is the reflected Chebyshev
depth, and reading the input diagonal at (e,e) yields the reversed ring color.

Graph (opset 12). The expensive (1,10,30,30) tensor is the FREE graph output
(a Gather, thresholded >0 by the harness); all counted intermediates are tiny.

  P      = ReduceSum(input, axes=[1])               (1,1,30,30) f32   present mask
  rowsum = ReduceSum(P, axes=[3])                    (1,1,30)          per-row count
  n      = ReduceMax(rowsum)                         ()                grid size
  t      = Abs(2*A - (n-1)) ; ru = Clip((t-1)/2, 0)  (30,)  f32        reflected depth
  e0     = Max(ru[:,None], ru[None,:])               (30,30) f32       reflected depth map
  e      = Where(P>0, e0, 29) -> Cast int32          (30,30)           mask outside -> col 29 (all-0)
  Dcol   = GatherElements(input, diag_idx, axis=3)   (1,10,30,1)       in[0,ch,k,k]
  D      = Squeeze(Dcol, axes=[3])                   (1,10,30)         diagonal colors
  out    = Gather(D, e, axis=2)                      (1,10,30,30)  f32  FREE output
Channel ch fires at (r,c) iff in[ch, e, e]==1, i.e. ring color at reflected
depth; outside the grid e=29 -> D[:,29]=0 (n<=18<29) so all channels 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task203.onnx"
TASK = 203


def build():
    A = np.arange(30, dtype=np.float32)
    diag_idx = np.zeros((1, 10, 30, 1), dtype=np.int64)
    for k in range(30):
        diag_idx[0, :, k, 0] = k

    init = [
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(A, "A"),                       # (30,)
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero16"),
        numpy_helper.from_array(np.array([30, 1], np.int64), "sh_col"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "sh_row"),
        numpy_helper.from_array(np.array(0.0, np.float32), "thr"),
        numpy_helper.from_array(np.array(29.0, np.float16), "c29"),
        numpy_helper.from_array(diag_idx, "diag_idx"),         # (1,10,30,1)
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["P"], axes=[1], keepdims=1),
        helper.make_node("ReduceSum", ["P"], ["rowsum"], axes=[3], keepdims=0),
        helper.make_node("ReduceMax", ["rowsum"], ["n"], keepdims=0),
        helper.make_node("Greater", ["P", "thr"], ["insideP"]),   # bool (1,1,30,30)
        helper.make_node("Squeeze", ["insideP"], ["inside"], axes=[0, 1]),  # bool (30,30)
        # ru = clip((|2A-(n-1)|-1)/2, 0), then cast to fp16
        helper.make_node("Mul", ["A", "two"], ["A2"]),
        helper.make_node("Sub", ["n", "one"], ["nm1"]),
        helper.make_node("Sub", ["A2", "nm1"], ["d0"]),
        helper.make_node("Abs", ["d0"], ["ad"]),
        helper.make_node("Sub", ["ad", "one"], ["ad1"]),
        helper.make_node("Mul", ["ad1", "half"], ["ruf"]),
        helper.make_node("Cast", ["ruf"], ["ru16"], to=TensorProto.FLOAT16),  # (30,)
        # e0 = max(0, ru col, ru row) in fp16
        helper.make_node("Reshape", ["ru16", "sh_col"], ["ru_c"]),  # (30,1)
        helper.make_node("Reshape", ["ru16", "sh_row"], ["ru_r"]),  # (1,30)
        helper.make_node("Max", ["ru_c", "ru_r", "zero16"], ["e0"]),  # (30,30) fp16
        # mask outside grid -> 29, single Where in fp16, then Cast to int32 for Gather
        helper.make_node("Where", ["inside", "e0", "c29"], ["em"]),   # (30,30) fp16
        helper.make_node("Cast", ["em"], ["e"], to=TensorProto.INT32),  # (30,30) int32
        # diagonal colors then gather
        helper.make_node("GatherElements", ["input", "diag_idx"], ["Dcol"], axis=3),
        helper.make_node("Squeeze", ["Dcol"], ["D"], axes=[3]),   # (1,10,30)
        helper.make_node("Gather", ["D", "e"], ["output"], axis=2),
    ]
    graph = helper.make_graph(
        nodes, "t203_ring_reverse",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
