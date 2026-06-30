#!/usr/bin/env python
"""Task 353 minimal rebuild (wave 3).

Rule (VERIFIED exact on all 271 examples, colors only {0,3,4}, grids up to
14x12): the grid holds exactly one 3 and one 4. The 3 moves one Chebyshev step
toward the 4 -- sign(r4-r3) in row, sign(c4-c3) in col -- vacating its old cell
(-> background 0) and landing on an (always-background) neighbor cell. The 4 and
all background stay. (3 and 4 are never initially adjacent, so the new 3 never
collides with the 4.)

Construction (opset 12, ScatterND onto the input one-hot; data=input and the
graph output are FREE, so cost = tiny index intermediates + constant params):

  s34   = Slice(input, ch3:5, 14x12)               (1,2,14,12) f32  1344 B  <- projection source
  rproj = ReduceSum(s34, axes=[3])                 (1,2,14)
  cproj = ReduceSum(s34, axes=[2])                 (1,2,12)
  r     = MatMul(rproj, iota14)                     (1,2,1)  [[r3],[r4]]
  c     = MatMul(cproj, iota12)                     (1,2,1)  [[c3],[c4]]
  rc    = Concat(r,c, axis=2)                       (1,2,2)  rows: (r3,c3),(r4,c4)
  o     = Slice(rc, chan 0)                         (1,1,2)  old 3 coords
  d     = Slice(rc, chan 1)                         (1,1,2)  4 coords
  n     = Add(o, Sign(Sub(d,o)))                    (1,1,2)  new 3 coords
  on2   = Reshape(Concat(o,n,axis1), [2,2])         (2,2)    [[r3,c3],[nr,nc]] float
  pos4  = Gather(on2, [0,0,1,1])                    (4,2)    old,old,new,new
  idxf  = Concat(prefix(4,2 const), pos4, axis=1)   (4,4)    [0,ch,row,col] float
  idx   = Cast(idxf, int64)                         (4,4)
  output = ScatterND(input, idx, upd)              free
  upd = [0,1,1,0]  (erase old ch3, set old ch0, set new ch3, clear new ch0)
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task353.onnx"
TASK = 353
H, W = 14, 12  # bounding region covering every example grid


def build():
    inits = [
        helper.make_tensor("st", TensorProto.INT64, [4], [0, 3, 0, 0]),
        helper.make_tensor("en", TensorProto.INT64, [4], [1, 5, H, W]),
        helper.make_tensor("iota14", TensorProto.FLOAT, [H, 1],
                           np.arange(H, dtype=np.float32)),
        helper.make_tensor("iota12", TensorProto.FLOAT, [W, 1],
                           np.arange(W, dtype=np.float32)),
        helper.make_tensor("o_st", TensorProto.INT64, [1], [0]),
        helper.make_tensor("o_en", TensorProto.INT64, [1], [1]),
        helper.make_tensor("d_st", TensorProto.INT64, [1], [1]),
        helper.make_tensor("d_en", TensorProto.INT64, [1], [2]),
        helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("rs22", TensorProto.INT64, [2], [2, 2]),
        helper.make_tensor("gidx", TensorProto.INT64, [4], [0, 0, 1, 1]),
        # [batch, channel] prefix per write (rows added next): old ch3, old ch0,
        # new ch3, new ch0
        helper.make_tensor("prefix", TensorProto.FLOAT, [4, 2],
                           [0, 3, 0, 0, 0, 3, 0, 0]),
        helper.make_tensor("upd", TensorProto.FLOAT, [4],
                           [0.0, 1.0, 1.0, 0.0]),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en"], ["s34"], name="n0"),
        helper.make_node("ReduceSum", ["s34"], ["rproj"], name="n1",
                         axes=[3], keepdims=0),
        helper.make_node("ReduceSum", ["s34"], ["cproj"], name="n2",
                         axes=[2], keepdims=0),
        helper.make_node("MatMul", ["rproj", "iota14"], ["r"], name="n3"),
        helper.make_node("MatMul", ["cproj", "iota12"], ["c"], name="n4"),
        helper.make_node("Concat", ["r", "c"], ["rc"], name="n5", axis=2),
        helper.make_node("Slice", ["rc", "o_st", "o_en", "ax1"], ["o"],
                         name="n6"),
        helper.make_node("Slice", ["rc", "d_st", "d_en", "ax1"], ["d"],
                         name="n7"),
        helper.make_node("Sub", ["d", "o"], ["dlt"], name="n8"),
        helper.make_node("Sign", ["dlt"], ["step"], name="n9"),
        helper.make_node("Add", ["o", "step"], ["nrc"], name="n10"),
        helper.make_node("Concat", ["o", "nrc"], ["on"], name="n11", axis=1),
        helper.make_node("Reshape", ["on", "rs22"], ["on2"], name="n12"),
        helper.make_node("Gather", ["on2", "gidx"], ["pos4"], name="n13",
                         axis=0),
        helper.make_node("Concat", ["prefix", "pos4"], ["idxf"], name="n14",
                         axis=1),
        helper.make_node("Cast", ["idxf"], ["idx"], name="n15",
                         to=TensorProto.INT64),
        helper.make_node("ScatterND", ["input", "idx", "upd"], ["output"],
                         name="n16"),
    ]
    graph = helper.make_graph(
        nodes, "t353_chebystep_scatter",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        inits)
    model = helper.make_model(
        graph, ir_version=8,
        opset_imports=[helper.make_opsetid("", 12)])
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    onnx.save(build(), OUT)
    print("saved", OUT)

    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={(mem + params) if mem is not None else None} points={points}")
    assert wrong == 0, "model not exact!"
