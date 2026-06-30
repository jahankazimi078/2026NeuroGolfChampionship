#!/usr/bin/env python3
"""Task 123 minimal rebuild: nested-L tiled to 10x10.

Rule (verified 265/265 numpy on train+test+arc-gen):
  The input is a "concentric squares" / nested-L of n nonzero colors in the
  top-left n x n block (n in {4,5}); cell (r,c)=seq[max(r,c)] where seq is the
  input diagonal colors. The output is the 10x10 nested-L with the same color
  sequence tiled periodically: out[r,c] = seq[max(r,c) % n], pad region all 0.

Graph (opset 12). One-hot input (1,10,30,30) f32:
  in5    = Slice/Reshape input top-left 5x5 -> (10,25)
  diagT  = MatMul(in5, E)            (10,5)   diagonal one-hot^T  [ch,k], E selects (k,k)
  sum0   = ReduceSum(Slice diagT ch0) ()      count of zero diag cells = 5-n
  n      = Sub(5, sum0)              ()        real grid size
  step1  = Cast(J - n >= 0)          (10,)     j >= n
  step2  = Cast(J - 2n >= 0)         (10,)     j >= 2n
  idx    = J - n*step1 - n*step2     (10,)     idx_j = j % n
  g      = Gather(idx, MXidx)        (100,)    g(outpos) = idx[max(r,c)]
  P      = relu(1 - (g-K5)^2)        (100,5)   one-hot of g over diagonal index
  out100 = MatMul(P, diagT^T)        (100,10)  selected color one-hot per outcell
  out4d  = Transpose/Reshape -> (1,10,10,10)
  output = Pad to (1,10,30,30) with 0   (pad region all 0 <= 0)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task123.onnx"
TASK = 123


def build():
    # constants
    J = np.arange(10, dtype=np.float32)
    K5c = np.arange(5, dtype=np.float32).reshape(5, 1)  # (5,1)
    # (30,30) const index map: max(r,c) inside top-left 10x10, else 10 (zero column).
    IDX = np.full((30, 30), 10, np.int64)
    for r in range(10):
        for c in range(10):
            IDX[r, c] = max(r, c)
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "c1"),
        numpy_helper.from_array(np.array([0], np.int64), "c0"),
        numpy_helper.from_array(np.array([10, 5], np.int64), "sh10_5"),
        numpy_helper.from_array(np.array(5.0, np.float32), "f5"),
        numpy_helper.from_array(J, "J"),
        numpy_helper.from_array(np.array(2.0, np.float32), "f2"),
        numpy_helper.from_array(K5c.astype(np.float16), "K5c"),
        numpy_helper.from_array(np.array(1.0, np.float16), "f1"),
        numpy_helper.from_array(np.array(-1.0, np.float32), "fm1"),
        numpy_helper.from_array(IDX, "IDX"),
        numpy_helper.from_array(np.zeros((1, 10, 1), np.float16), "zcol"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
    ]
    # per-diagonal-cell slice bounds (start/end on axes 2,3)
    for k in range(5):
        init.append(numpy_helper.from_array(np.array([k, k], np.int64), f"ds{k}"))
        init.append(numpy_helper.from_array(np.array([k + 1, k + 1], np.int64), f"de{k}"))

    nodes = []
    diag_cells = []
    for k in range(5):
        nodes.append(helper.make_node(
            "Slice", ["input", f"ds{k}", f"de{k}", "ax23"], [f"dc{k}"]))  # (1,10,1,1)
        diag_cells.append(f"dc{k}")
    nodes += [
        helper.make_node("Concat", diag_cells, ["diagf"], axis=3),            # (1,10,1,5) f32
        helper.make_node("Cast", ["diagf"], ["diagfh"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["diagfh", "sh10_5"], ["diagT"]),         # (10,5) f16 [ch,k]
        helper.make_node("Slice", ["diagT", "c0", "c1", "c0"], ["diag0"]),     # (1,5) channel0 row
        helper.make_node("ReduceSum", ["diag0"], ["sum0h"], keepdims=0),       # () f16 = 5-n
        helper.make_node("Cast", ["sum0h"], ["sum0"], to=TensorProto.FLOAT),
        helper.make_node("Sub", ["f5", "sum0"], ["n"]),                        # () = n
        # step1 = (J - n >= 0)  via J-n > -1
        helper.make_node("Sub", ["J", "n"], ["jn"]),
        helper.make_node("Greater", ["jn", "fm1"], ["s1b"]),
        helper.make_node("Cast", ["s1b"], ["s1"], to=TensorProto.FLOAT),
        # step2 = (J - 2n >= 0)
        helper.make_node("Mul", ["n", "f2"], ["n2"]),
        helper.make_node("Sub", ["J", "n2"], ["j2n"]),
        helper.make_node("Greater", ["j2n", "fm1"], ["s2b"]),
        helper.make_node("Cast", ["s2b"], ["s2"], to=TensorProto.FLOAT),
        # idx = J - n*s1 - n*s2  (idx_j = j % n), shape (10,)
        helper.make_node("Mul", ["s1", "n"], ["ns1"]),
        helper.make_node("Mul", ["s2", "n"], ["ns2"]),
        helper.make_node("Add", ["ns1", "ns2"], ["nsum"]),
        helper.make_node("Sub", ["J", "nsum"], ["idxf"]),                      # (10,) f32
        helper.make_node("Cast", ["idxf"], ["idx"], to=TensorProto.FLOAT16),
        # Pj (5,10) = relu(1 - (K5c - idx)^2)  one-hot of idx_j over diag index k
        helper.make_node("Unsqueeze", ["idx"], ["idx1"], axes=[0]),           # (1,10) f16
        helper.make_node("Sub", ["K5c", "idx1"], ["dgk"]),                     # (5,10) f16
        helper.make_node("Mul", ["dgk", "dgk"], ["dgk2"]),                     # (5,10)
        helper.make_node("Sub", ["f1", "dgk2"], ["om"]),                       # (5,10)
        helper.make_node("Relu", ["om"], ["Pj"]),                              # (5,10)
        # colorByJ (10ch,10j) = diagT @ Pj
        helper.make_node("MatMul", ["diagT", "Pj"], ["colorByJ"]),             # (10,10) f16 [ch,j]
        helper.make_node("Unsqueeze", ["colorByJ"], ["cbj1"], axes=[0]),      # (1,10,10)
        helper.make_node("Concat", ["cbj1", "zcol"], ["cbz"], axis=2),         # (1,10,11)
        # gather along j-axis (axis=2): out[0,ch,r,c]=cbz[ch, IDX[r,c]]
        helper.make_node("Gather", ["cbz", "IDX"], ["output"], axis=2),        # (1,10,30,30) FREE
    ]

    graph = helper.make_graph(
        nodes, "t123_nestedL",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
