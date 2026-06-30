#!/usr/bin/env python3
"""Task 177 minimal rebuild: crop nonzero bbox + mirror left-right.

Rule (verified 265/265 in numpy): the input contains a single non-zero object;
output = the bounding-box crop of the non-zero cells, mirrored left-right.
Output size varies 4..8 x 4..8.

Approach (matmul selectors, no per-example lookup):
  fg     = ReduceMax(input[:,1:10])                 (1,1,30,30)  foreground occ
  rowocc = ReduceMax over W  -> (1,1,30,1)          1 iff row has fg
  colocc = ReduceMax over H  -> (1,1,1,30)          1 iff col has fg
  Row selector Sr(8,30): Sr[i,r]=1 iff r is the i-th fg row top-down.
    crow = CumSum(rowocc) along H ; Sr = (crow == i+1) & rowocc, i=0..7
  Col selector Sc(30,8) WITH MIRROR: Sc[c,j]=1 iff c is the j-th fg col from the
    RIGHT.  ccol = reverse-CumSum(colocc) along W ; Sc[:,j]=(ccol==j+1)&colocc.
  Per channel: Y[ch] = Sr @ X[ch] @ Sc  -> (1,10,8,8) one-hot crop (mirrored).
  Pad to (1,10,30,30); threshold>0 gives the harness output.

Everything is built from cheap comparisons against tiny const index vectors;
no large tables.  Intermediates kept in fp16 / bool.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task177.onnx"
TASK = 177
K = 8  # max output dim


def build():
    # index constants
    rk = np.arange(1, K + 1, dtype=np.float32)  # 1..8
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "c1"),
        numpy_helper.from_array(np.array([10], np.int64), "c10"),
        # rank target vectors
        numpy_helper.from_array(rk.reshape(1, 1, K, 1), "rkr"),   # (1,1,8,1)
        numpy_helper.from_array(rk.reshape(1, 1, 1, K), "rkc"),   # (1,1,1,8)
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 30 - K, 30 - K],
                                         np.int64), "pads"),
    ]
    nodes = [
        # ---- foreground row/col occupancy, computed on SMALL tensors ----
        # reduce W first -> (1,10,30,1); drop ch0; reduce ch -> rowocc (1,1,30,1)
        helper.make_node("ReduceMax", ["input"], ["rW"], axes=[3], keepdims=1),
        helper.make_node("Slice", ["rW", "c1", "c10", "c1"], ["rW9"]),  # (1,9,30,1)
        helper.make_node("ReduceMax", ["rW9"], ["rowocc"], axes=[1],
                         keepdims=1),                       # (1,1,30,1)
        # reduce H first -> (1,10,1,30); drop ch0; reduce ch -> colocc (1,1,1,30)
        helper.make_node("ReduceMax", ["input"], ["rH"], axes=[2], keepdims=1),
        helper.make_node("Slice", ["rH", "c1", "c10", "c1"], ["rH9"]),  # (1,9,1,30)
        helper.make_node("ReduceMax", ["rH9"], ["colocc"], axes=[1],
                         keepdims=1),                       # (1,1,1,30)
        # ranks via cumsum
        helper.make_node("CumSum", ["rowocc", "ax2"], ["crow"]),       # (1,1,30,1)
        helper.make_node("CumSum", ["colocc", "ax3rev"], ["ccol"]),    # reverse
        # occupancy aligned to the matmul axis (30) of each selector (fp32)
        helper.make_node("Reshape", ["rowocc", "rs_row"], ["roccT"]),  # (1,1,1,30)
        helper.make_node("Reshape", ["colocc", "rs_col"], ["coccT"]),  # (1,1,30,1)
        # selectors (fp32): Sr (1,1,8,30): (rkr == crow^T) & rowocc
        helper.make_node("Reshape", ["crow", "rs_row"], ["crowT"]),    # (1,1,1,30)
        helper.make_node("Equal", ["rkr", "crowT"], ["Sr_b"]),         # (1,1,8,30) bool
        helper.make_node("Cast", ["Sr_b"], ["Sr0"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["Sr0", "roccT"], ["Sr"]),             # mask leading cols
        # Sc (1,1,30,8): (ccol^T == rkc) & colocc
        helper.make_node("Reshape", ["ccol", "rs_col"], ["ccolT"]),    # (1,1,30,1)
        helper.make_node("Equal", ["ccolT", "rkc"], ["Sc_b"]),         # (1,1,30,8) bool
        helper.make_node("Cast", ["Sc_b"], ["Sc0"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["Sc0", "coccT"], ["Sc"]),             # mask leading rows
        # per-channel crop directly on the FREE fp32 input:  Y = Sr @ input @ Sc
        helper.make_node("MatMul", ["Sr", "input"], ["T1"]),  # (1,10,8,30) fp32
        helper.make_node("MatMul", ["T1", "Sc"], ["Y"]),      # (1,10,8,8) fp32 >=0
        # Y has exactly the selected one-hot cell = 1, else 0; pad to full grid.
        # output is fp32 and FREE; harness thresholds >0.0 so this is exact.
        helper.make_node("Pad", ["Y", "pads", "zero"], ["output"]),
    ]
    # extra constants referenced above
    init += [
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3rev"),
        numpy_helper.from_array(np.array([1, 1, 1, 30], np.int64), "rs_row"),
        numpy_helper.from_array(np.array([1, 1, 30, 1], np.int64), "rs_col"),
        numpy_helper.from_array(np.array(0, np.float32), "zero"),
    ]

    graph = helper.make_graph(
        nodes, "t177_crop_mirror",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    # reverse cumsum needs the 'reverse' attr; set on the col CumSum node
    for n in model.graph.node:
        if n.op_type == "CumSum" and n.output[0] == "ccol":
            n.attribute.append(helper.make_attribute("reverse", 1))
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
