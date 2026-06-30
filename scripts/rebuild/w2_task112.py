#!/usr/bin/env python
"""Task 112 minimal rebuild: complete color-2 pattern to 4-fold symmetry about
the center of the 2x2 block of 3s.

Rule (verified 266/266 in numpy): the input contains a 2x2 block of color 3 and
a color-2 sub-pattern (colors are always {0,2,3}).  The output reflects the 2s
across both the horizontal and vertical axes through the center of the 3-block
(center sits between the two 3-rows and the two 3-cols, so rsum=r0+r1 and
csum=c0+c1 are odd).  3s are kept; only 0->2 changes occur; reflections never
land on a 3.

Graph (opset 12).  The reflection union factorizes as a pair of matmuls:
  out2[a,d] = OR_{b,c} c2[b,c] * Rmat[a,b] * Cmat[c,d]  with
  Rmat[a,b] = 1 iff a==b or a+b==rsum ;  Cmat[c,d] = 1 iff c==d or c+d==csum.

  c3   = Slice(input,3:4,axis1)                 (1,1,30,30)
  c2   = Slice(input,2:3,axis1)                 (1,1,30,30)
  r2   = ReduceSum(c3 * RG)   = 2*rsum   scalar   (RG[a,b]=a const)
  s2   = ReduceSum(c3 * CG)   = 2*csum   scalar   (CG[a,b]=b const)
  Rmat = Equal(II2, r2) | DIAG               (II2[a,b]=2(a+b) const, DIAG=eye)
  Cmat = Equal(II2, s2) | DIAG
  c2sq = Reshape(c2,(30,30))
  T    = MatMul(Rmat_f, c2sq)                (30,30)
  U    = MatMul(T, Cmat_f)                   (30,30)
  cond = Greater(U,0.5)  -> (30,30) bool -> Reshape (1,1,30,30)
  out  = Where(cond, e2(10,1,1), input)      (1,10,30,30) bool  (FREE output)

rsum/csum recovered as 2*rsum so the constants are integers and the Equal is
exact in fp32 (values <= 116, exactly representable).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task112.onnx"
TASK = 112


def build():
    # arange-30 as a column (30,1) and a row (1,30); broadcasting builds the
    # (30,30) reflection matrices without any 900-element constant.
    AVcol = np.arange(30, dtype=np.float32).reshape(30, 1)
    AVrow = np.arange(30, dtype=np.float32).reshape(1, 30)
    e2 = np.zeros((10, 1, 1), np.float32)
    e2[2, 0, 0] = 1.0

    init = [
        numpy_helper.from_array(np.array([2], np.int64), "s2i"),
        numpy_helper.from_array(np.array([3], np.int64), "s3i"),
        numpy_helper.from_array(np.array([4], np.int64), "s4i"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        # weight = index/2 ; each 3-row/col has exactly 2 cells, so the weighted
        # ReduceSum yields rsum = r0+r1 (resp. csum) directly.
        numpy_helper.from_array(0.5 * AVcol.reshape(1, 1, 30, 1), "RW"),
        numpy_helper.from_array(0.5 * AVrow.reshape(1, 1, 1, 30), "CW"),
        # arange column/row (fp16) for the antidiagonal by broadcast,
        # and the identity diagonal as a constant (900 params < 2700 mem).
        numpy_helper.from_array(AVcol.astype(np.float16), "AVc"),
        numpy_helper.from_array(AVrow.astype(np.float16), "AVr"),
        numpy_helper.from_array(np.eye(30, dtype=bool), "DIAGb"),
        numpy_helper.from_array(np.array([30, 30], np.int64), "sh3030"),
        numpy_helper.from_array(np.array([1, 1, 30, 30], np.int64), "sh1130"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(e2, "e2"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s3i", "s4i", "ax1"], ["c3"]),
        helper.make_node("Slice", ["input", "s2i", "s3i", "ax1"], ["c2"]),
        # 2*rsum: reduce c3 over cols -> (1,1,30,1), weight by row index, reduce
        helper.make_node("ReduceSum", ["c3"], ["c3row"], axes=[3], keepdims=1),
        helper.make_node("Mul", ["c3row", "RW"], ["c3r"]),
        helper.make_node("ReduceSum", ["c3r"], ["r2f"], keepdims=0),
        helper.make_node("Cast", ["r2f"], ["r2"], to=TensorProto.FLOAT16),
        # 2*csum: reduce c3 over rows -> (1,1,1,30), weight by col index, reduce
        helper.make_node("ReduceSum", ["c3"], ["c3col"], axes=[2], keepdims=1),
        helper.make_node("Mul", ["c3col", "CW"], ["c3c"]),
        helper.make_node("ReduceSum", ["c3c"], ["s2f"], keepdims=0),
        helper.make_node("Cast", ["s2f"], ["s2"], to=TensorProto.FLOAT16),
        # row reflection: (b == rsum - a) OR (a == b) ; AVr == (r2 - AVc)
        helper.make_node("Sub", ["r2", "AVc"], ["RrhsR"]),
        helper.make_node("Equal", ["AVr", "RrhsR"], ["Req"]),
        helper.make_node("Or", ["Req", "DIAGb"], ["Rb"]),
        helper.make_node("Cast", ["Rb"], ["Rmat"], to=TensorProto.FLOAT16),
        # col reflection: (d == csum - c) OR (c == d) ; AVr == (s2 - AVc)
        helper.make_node("Sub", ["s2", "AVc"], ["CrhsR"]),
        helper.make_node("Equal", ["AVr", "CrhsR"], ["Ceq"]),
        helper.make_node("Or", ["Ceq", "DIAGb"], ["Cb"]),
        helper.make_node("Cast", ["Cb"], ["Cmat"], to=TensorProto.FLOAT16),
        # union via two matmuls (fp16, values <=4 -> exact)
        helper.make_node("Cast", ["c2"], ["c2h"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["c2h", "sh3030"], ["c2sq"]),
        helper.make_node("MatMul", ["Rmat", "c2sq"], ["T"]),
        helper.make_node("MatMul", ["T", "Cmat"], ["U"]),
        helper.make_node("Greater", ["U", "half"], ["condsq"]),
        helper.make_node("Reshape", ["condsq", "sh1130"], ["cond"]),
        helper.make_node("Where", ["cond", "e2", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t112_sym4",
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
