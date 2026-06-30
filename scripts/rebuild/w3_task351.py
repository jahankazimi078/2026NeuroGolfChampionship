#!/usr/bin/env python3
"""Task 351 minimal rebuild: symmetry-recovered 5x5 patch.

Rule (verified 265/265 in numpy): every input is a 16x16 grid with full H+V
(=180-degree) mirror symmetry, with a 5x5 block occluded by color 3 at a
variable position. The output is that 5x5 patch recovered from its 180-degree
mirror image (which is never itself occluded), i.e. rot180(input) cropped at the
block's bounding box and moved to the top-left corner.

Graph (opset 12):
  Xr   = Slice(input, axes=[2,3], starts=[15,15], ends=[-17,-17], steps=[-1,-1])
         -> (1,10,16,16)  crop top-left 16x16 AND rotate 180 in one op
  m    = Slice(input, axes=[1,2,3], starts=[3,0,0], ends=[4,16,16])
         -> (1,1,16,16)   the color-3 (occlusion) mask in the 16x16 grid
  rh   = ReduceSum(m, axes=[1,2,3? ])  -> rows that contain a 3   (16,)
  ch_  = cols that contain a 3                                    (16,)
  rcum = TriL16 @ rh   (running index 1..5 over the 5 occluded rows)
  ccum = TriL16 @ ch_
  Rsel = (rcum == [1..5]) & rh   -> (5,16) selection matrix
  Csel = (ccum == [1..5]) & ch_  -> (5,16)
  out  = Rsel @ Xr @ Csel^T -> (1,10,5,5) one-hot, pad to (1,10,30,30)
Each output cell is exactly one-hot, so threshold>0 reproduces it exactly.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task351.onnx"
TASK = 351
N = 16  # grid size


def build():
    # cumsum operator (integer 1s -> FP-exact). Each occluded row/col holds
    # exactly 5 color-3 cells, so the running count over the 5 occluded
    # rows/cols is 5,10,15,20,25 -> match against kvec (FP-exact integers).
    tril = np.tril(np.ones((N, N), np.float32))
    kvec = np.array([5, 10, 15, 20, 25], np.float32).reshape(5, 1)
    init = [
        # Slice params for crop+rotate (Xr): drop channel 0 (never in output),
        # take channels 1..9, crop top-left 16x16, and rotate 180.
        numpy_helper.from_array(np.array([1, 15, 15], np.int64), "r_starts"),
        numpy_helper.from_array(np.array([10, -2**63, -2**63], np.int64),
                                "r_ends"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "r_axes"),
        numpy_helper.from_array(np.array([1, -1, -1], np.int64), "r_steps"),
        # Slice params for mask m (channel 3, 16x16)
        numpy_helper.from_array(np.array([3, 0, 0], np.int64), "m_starts"),
        numpy_helper.from_array(np.array([4, N, N], np.int64), "m_ends"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "m_axes"),
        numpy_helper.from_array(tril, "tril"),
        numpy_helper.from_array(kvec, "kvec"),
        # pad: channel front +1 (restore dropped ch0 as zeros), spatial to 30.
        numpy_helper.from_array(np.array([0, 1, 0, 0, 0, 0, 25, 25], np.int64),
                                "pads"),
    ]
    nodes = [
        # crop top-left 16x16 and rotate 180 in one slice
        helper.make_node("Slice",
                         ["input", "r_starts", "r_ends", "r_axes", "r_steps"],
                         ["Xr"]),
        # occlusion mask m (1,1,16,16)
        helper.make_node("Slice",
                         ["input", "m_starts", "m_ends", "m_axes"], ["m"]),
        # rows that contain a 3: reduce over channel(1) and width(3) -> (16,1)?
        # m is (1,1,16,16). ReduceSum over axes 0,1,3 -> (16,) on axis 2.
        helper.make_node("ReduceSum", ["m"], ["rh"], axes=[0, 1, 3],
                         keepdims=0),
        helper.make_node("ReduceSum", ["m"], ["ch_"], axes=[0, 1, 2],
                         keepdims=0),
        # running index along selected rows/cols
        helper.make_node("MatMul", ["tril", "rh"], ["rcum"]),  # (16,)
        helper.make_node("MatMul", ["tril", "ch_"], ["ccum"]),
        # Rsel/Csel (5,16): running-count==k AND row/col is itself occluded.
        # The cumsum plateaus at 25 for all rows past the block, so the bare
        # Equal would also fire on those rows; gate it by the occlusion count
        # (rh/ch_ are 0 or 5) via Mul. Output scale is positive => threshold>0
        # unaffected.
        helper.make_node("Equal", ["rcum", "kvec"], ["Rsel_b"]),  # (5,16) bool
        helper.make_node("Equal", ["ccum", "kvec"], ["Csel_b"]),
        helper.make_node("Cast", ["Rsel_b"], ["Rsel_e"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["Csel_b"], ["Csel_e"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["Rsel_e", "rh"], ["Rsel"]),   # (5,16)
        helper.make_node("Mul", ["Csel_e", "ch_"], ["Csel"]),
        # out = Rsel @ Xr @ Csel^T
        # Rsel (5,16) @ Xr (1,9,16,16) -> (1,9,5,16)
        helper.make_node("MatMul", ["Rsel", "Xr"], ["t1"]),
        # need Csel^T (16,5)
        helper.make_node("Transpose", ["Csel"], ["CselT"], perm=[1, 0]),
        helper.make_node("MatMul", ["t1", "CselT"], ["out5"]),  # (1,10,5,5)
        # Pad the tiny 5x5 result with 0 straight into the (1,10,30,30) graph
        # output (output tensor is FREE). out5 is positive on the selected
        # color and 0 elsewhere, so the harness threshold>0 reproduces the
        # exact one-hot.
        helper.make_node("Pad", ["out5", "pads"], ["output"]),  # (1,10,30,30)
    ]
    graph = helper.make_graph(
        nodes, "t351_symrecover",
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
