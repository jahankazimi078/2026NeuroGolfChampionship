#!/usr/bin/env python3
"""Task 355 minimal rebuild: 2x2 quadrant grid, output = quadrant with most noise.

Rule (verified 267/267 in numpy): the input is a 2x2 tiling of solid-color
rectangular quadrants (4 region colors) sprinkled with a single "noise" color
(the rarest present color). Each region color c occupies exactly its bounding
box = {rows where c appears} x {cols where c appears} (the quadrant is a solid
rectangle, so rowHas x colHas reproduces the box exactly -- no span-fill needed).
The output (a 1x1 grid) is the region color whose bounding box contains the most
noise pixels.

Tensor-algebra form, with X = one-hot input (1,10,30,30):
  counts[c]  = sum_{r,w} X[c,r,w]                         present-color totals
  noise      = argmin_c counts[c] over present colors     (rarest present color)
  rowHas[c,r]= 1 iff color c appears in row r             (ReduceSum over w, >0)
  colHas[c,w]= 1 iff color c appears in col w             (ReduceSum over h, >0)
  nm[r,w]    = X[noise,r,w]                               noise mask
  score[c]   = sum_{r,w} nm[r,w]*rowHas[c,r]*colHas[c,w]  noise pixels in box(c)
             = sum_r rowHas[c,r] * (nm @ colHas^T)[r,c]
  out        = argmax_c score[c]  (noise channel forced to -1)
Output: one-hot of `out` at cell (0,0), zeros elsewhere -> (1,10,30,30) uint8.

Graph (opset 12). The MatMul reduction keeps the largest float intermediate at
(1,30,10)=300 elements instead of a (1,10,30,30)=9000 box; no large initializers.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task355.onnx"
TASK = 355


def build():
    init = [
        numpy_helper.from_array(np.array(0.0, np.float32), "z0"),
        numpy_helper.from_array(np.array(1e9, np.float32), "BIG"),
        numpy_helper.from_array(np.array(-1.0, np.float32), "NEG"),
        numpy_helper.from_array(np.arange(10, dtype=np.int64).reshape(1, 10), "ar"),
        numpy_helper.from_array(np.array([1, 30, 30], np.int64), "sh_nm"),
        numpy_helper.from_array(np.array([1, 10, 1, 1], np.int64), "sh_oh"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 29, 29], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padval"),
    ]
    nodes = [
        # present-color counts -> noise (rarest present) channel
        helper.make_node("ReduceSum", ["input"], ["counts"], axes=[2, 3], keepdims=0),  # (1,10)
        helper.make_node("Greater", ["counts", "z0"], ["present"]),                      # (1,10)
        helper.make_node("Where", ["present", "counts", "BIG"], ["masked"]),             # (1,10)
        helper.make_node("ArgMin", ["masked"], ["noise"], axis=1, keepdims=1),           # (1,1)
        helper.make_node("Reshape", ["noise", "scl"], ["noisescl"]),                     # () scalar
        # row / col presence per color
        helper.make_node("ReduceSum", ["input"], ["rowsum"], axes=[3], keepdims=0),      # (1,10,30) [c,r]
        helper.make_node("ReduceSum", ["input"], ["colsum"], axes=[2], keepdims=0),      # (1,10,30) [c,w]
        helper.make_node("Greater", ["rowsum", "z0"], ["rowHasB"]),
        helper.make_node("Greater", ["colsum", "z0"], ["colHasB"]),
        helper.make_node("Cast", ["rowHasB"], ["rowHas"], to=TensorProto.FLOAT16),       # (1,10,30) [c,r]
        helper.make_node("Cast", ["colHasB"], ["colHas"], to=TensorProto.FLOAT16),       # (1,10,30) [c,w]
        # noise mask (fp16)
        helper.make_node("Gather", ["input", "noise"], ["nm0"], axis=1),                 # (1,1,30,30) f32
        helper.make_node("Cast", ["nm0"], ["nm0h"], to=TensorProto.FLOAT16),             # (1,1,30,30) f16
        helper.make_node("Reshape", ["nm0h", "sh_nm"], ["nm"]),                          # (1,30,30) [.,r,w]
        # T[.,r,c] = nm[.,r,w] @ colHasT[.,w,c]
        helper.make_node("Transpose", ["colHas"], ["colHasT"], perm=[0, 2, 1]),          # (1,30,10) [.,w,c]
        helper.make_node("MatMul", ["nm", "colHasT"], ["T"]),                            # (1,30,10) [.,r,c]
        helper.make_node("Transpose", ["rowHas"], ["rowHasT"], perm=[0, 2, 1]),          # (1,30,10) [.,r,c]
        helper.make_node("Mul", ["rowHasT", "T"], ["prod"]),                             # (1,30,10) f16
        helper.make_node("ReduceSum", ["prod"], ["scoreh"], axes=[1], keepdims=0),       # (1,10) f16
        helper.make_node("Cast", ["scoreh"], ["score"], to=TensorProto.FLOAT),           # (1,10) f32
        # force noise channel to NEG, then argmax
        helper.make_node("Equal", ["ar", "noise"], ["isnoise"]),                         # (1,10) bool
        helper.make_node("Where", ["isnoise", "NEG", "score"], ["score2"]),              # (1,10)
        helper.make_node("ArgMax", ["score2"], ["out"], axis=1, keepdims=1),             # (1,1)
        # one-hot of out at cell (0,0)
        helper.make_node("Equal", ["ar", "out"], ["oh2d"]),                              # (1,10) bool
        helper.make_node("Reshape", ["oh2d", "sh_oh"], ["oh"]),                          # (1,10,1,1)
        helper.make_node("Cast", ["oh"], ["ohu"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["ohu", "pads", "padval"], ["output"]),                  # (1,10,30,30)
    ]
    graph = helper.make_graph(
        nodes, "t355_quad_noise",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])],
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
