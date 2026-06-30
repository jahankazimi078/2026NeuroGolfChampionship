#!/usr/bin/env python3
"""Task 132 minimal rebuild: per-color bounding-box fill.

Rule (verified 267/267 in numpy, full one-hot incl. pad): every nonzero color
appears in exactly two cells. For each color c fill the axis-aligned bounding
box spanned by its two cells with c. Boxes never overlap in the data; background
(color 0) cells inside the grid stay 0; outside the grid stays 0.

Cheap formulation (no (1,10,30,30) intermediate):
  rowmask_k[r] = (some k-cell row <= r) AND (>= r)   via MatMul w/ triangular Ms
  colmask_k[c] = same over columns
  A[k,r] = k * rowmask_k[r]                            (1,10,30)
  label[r,c] = sum_k A[k,r] * colmask_k[c]  = A^T @ colmask   (1,30,30)
  pad/background sentinel: label += (1-present)*100   so pad never equals 0..9
  output[j] = Equal(label, j)                          (1,10,30,30) bool (FREE)
Background (color 0) inside grid: label==0 -> channel 0 fires; pad: label==100
-> nothing fires. Colored cells: label==k -> channel k fires.
Largest intermediate is a (1,30,30) / (1,1,30,30) float (900 elems).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task132.onnx"
TASK = 132


def build():
    Mdown = np.triu(np.ones((30, 30), np.float32))  # Mdown[i,j]=1 if i<=j
    Mup = np.tril(np.ones((30, 30), np.float32))     # Mup[i,j]=1 if i>=j
    cvec = np.arange(10, dtype=np.float32).reshape(1, 10, 1)
    rng = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(Mdown, "Mdown"),
        numpy_helper.from_array(Mup, "Mup"),
        numpy_helper.from_array(cvec, "cvec"),
        numpy_helper.from_array(rng, "rng"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(100.0, np.float32), "hund"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
    ]
    nodes = [
        # per-channel row/col presence (1,10,30) float
        helper.make_node("ReduceMax", ["input"], ["rowhas"],
                         axes=[3], keepdims=0),
        helper.make_node("ReduceMax", ["input"], ["colhas"],
                         axes=[2], keepdims=0),
        # rowmask: any marker at-or-before AND at-or-after
        helper.make_node("MatMul", ["rowhas", "Mdown"], ["rcd"]),
        helper.make_node("MatMul", ["rowhas", "Mup"], ["rcu"]),
        helper.make_node("Mul", ["rcd", "rcu"], ["rprod"]),
        helper.make_node("Greater", ["rprod", "zero"], ["rmB"]),
        helper.make_node("Cast", ["rmB"], ["rmask"], to=TensorProto.FLOAT),
        # colmask
        helper.make_node("MatMul", ["colhas", "Mdown"], ["ccd"]),
        helper.make_node("MatMul", ["colhas", "Mup"], ["ccu"]),
        helper.make_node("Mul", ["ccd", "ccu"], ["cprod"]),
        helper.make_node("Greater", ["cprod", "zero"], ["cmB"]),
        helper.make_node("Cast", ["cmB"], ["cmask"], to=TensorProto.FLOAT),
        # A = k * rowmask  (1,10,30); label = A^T @ colmask (1,30,30)
        helper.make_node("Mul", ["rmask", "cvec"], ["A"]),
        helper.make_node("Transpose", ["A"], ["At"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["At", "cmask"], ["label"]),
        # present (1,1,30,30); pad sentinel: label += (1-present)*100
        helper.make_node("ReduceMax", ["input"], ["present"],
                         axes=[1], keepdims=1),
        helper.make_node("Sub", ["one", "present"], ["notp"]),
        helper.make_node("Mul", ["notp", "hund"], ["sent"]),
        helper.make_node("Unsqueeze", ["label"], ["label4"], axes=[1]),
        helper.make_node("Add", ["label4", "sent"], ["ladj"]),
        # output[j] = (label == j)  (1,10,30,30) bool, FREE output
        helper.make_node("Equal", ["ladj", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t132_bbox_fill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
