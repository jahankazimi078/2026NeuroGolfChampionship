#!/usr/bin/env python3
"""Task 183 minimal rebuild: framed-quadrant recolor of an 8-mask.

Rule (verified 265/265 in numpy):
  The HxH input (H in {6,8,10}) has a 1-colored frame at rows/cols 1 and H-2.
  Four corner pixels hold colors: TL=in[0,0], TR=in[0,H-1], BL=in[H-1,0],
  BR=in[H-1,H-1].  Inside the frame, rows/cols 2..H-3 hold an 8-mask of size
  n x n (n = H-4).  The output is n x n: each 8-cell is recolored by the color
  of the input corner of its quadrant (top/bottom x left/right, split at n/2 in
  output coords = H/2 in input coords); gaps (non-8) -> 0.

Graph (opset 12, ir_version 8): everything lives in a 10x10 / 6x6 frame.
  idx30 = Conv1x1(input, [0..9])              (1,1,30,30) f32  colour grid
  idx2  = Reshape(Slice(idx30, 0:10,0:10), (10,10))            value grid
  H     = sum( idx2[1,:] == 1 )               scalar   (row 1 = all-1 frame)
  a10   = [0..9] ; lastsel = Equal(a10, H-1)  (10,) selector at index H-1
  Rsel  = Csel = [e0 ; lastsel]               (2,10)
  C2    = Rsel @ idx2 @ Rsel^T                (2,2) = [[TL,TR],[BL,BR]]
  n = H-4 ; top = 2*a6 < n ; inn = a6 < n ; bot = inn - top   (6,1)
  QR = [top | bot] (6,2) ; QL = QR^T (2,6)
  Co = QR @ C2 @ QL                           (6,6) quadrant colour field
  mask8 = Equal(idx2[2:8,2:8], 8)             (6,6) bool
  field = Co * mask8                          (6,6) colour index, 0 elsewhere
  valid = inn(6,1) * inn(1,6)                 (6,6) in-output mask
  fieldS= Where(valid, field, -1)             (6,6)  -1 sentinel outside grid
  out6  = Equal(fieldS(1,1,6,6), [0..9](1,10,1,1))  (1,10,6,6) bool
  out   = Pad(out6, ..., False) -> (1,10,30,30) bool  (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task183.onnx"
TASK = 183


def build():
    # All work downstream of the colour grid is done in fp16 (colours 0-9 are
    # exact in fp16) to halve every small intermediate.
    a6 = np.arange(6, dtype=np.float16)
    a10 = np.arange(10, dtype=np.float16)
    e0_10 = np.zeros((1, 10), np.float16)
    e0_10[0, 0] = 1.0

    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "w_val"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "s00"),
        numpy_helper.from_array(np.array([10, 10], np.int64), "e1010"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array([10, 10], np.int64), "sh1010"),
        # row 1 of idx2 -> H = count of 1s
        numpy_helper.from_array(np.array([1], np.int64), "one"),
        numpy_helper.from_array(np.array([2], np.int64), "two_i"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one_f"),
        numpy_helper.from_array(a10.reshape(1, 10), "a10r"),   # (1,10)
        numpy_helper.from_array(e0_10, "e0row"),               # (1,10)
        # inner-mask slice idx2[2:8,2:8]
        numpy_helper.from_array(np.array([2, 2], np.int64), "s22"),
        numpy_helper.from_array(np.array([8, 8], np.int64), "e88"),
        numpy_helper.from_array(np.array([0, 1], np.int64), "ax01"),
        numpy_helper.from_array(np.array(8.0, np.float16), "eight"),
        # 6x6 frame constants
        numpy_helper.from_array(a6.reshape(6, 1), "a6c"),      # (6,1)
        numpy_helper.from_array(np.array(2.0, np.float16), "two_f"),
        numpy_helper.from_array(np.array(4.0, np.float16), "four_f"),
        numpy_helper.from_array(np.array(-1.0, np.float16), "neg1"),
        numpy_helper.from_array(np.array([1, 6], np.int64), "sh16"),
        numpy_helper.from_array(np.array([1, 1, 6, 6], np.int64), "sh1166"),
        # pad (1,10,6,6) -> (1,10,30,30)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 24], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padzero"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "w_val"], ["idx30"]),
        helper.make_node("Slice", ["idx30", "s00", "e1010", "ax23"], ["idx10f"]),
        helper.make_node("Cast", ["idx10f"], ["idx10"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["idx10", "sh1010"], ["idx2"]),
        # H = count of 1s in row 1
        helper.make_node("Slice", ["idx2", "one", "two_i", "ax0"], ["row1"]),
        helper.make_node("Equal", ["row1", "one_f"], ["row1is1"]),  # (1,10) bool
        helper.make_node("Cast", ["row1is1"], ["row1f"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", ["row1f"], ["Hs"], keepdims=0),  # scalar
        # last selector (1,10) = Equal(a10, H-1)
        helper.make_node("Sub", ["Hs", "one_f"], ["Hm1"]),
        helper.make_node("Equal", ["a10r", "Hm1"], ["last_b"]),  # (1,10) bool
        helper.make_node("Cast", ["last_b"], ["lastsel"], to=TensorProto.FLOAT16),
        helper.make_node("Concat", ["e0row", "lastsel"], ["Rsel"], axis=0),  # (2,10)
        # C2 = Rsel @ idx2 @ Rsel^T
        helper.make_node("MatMul", ["Rsel", "idx2"], ["RI"]),    # (2,10)
        helper.make_node("Transpose", ["Rsel"], ["RselT"], perm=[1, 0]),  # (10,2)
        helper.make_node("MatMul", ["RI", "RselT"], ["C2"]),     # (2,2)
        # n = H-4 ; top/inn/bot over a6 (6,1)
        helper.make_node("Sub", ["Hs", "four_f"], ["n"]),        # scalar
        helper.make_node("Mul", ["a6c", "two_f"], ["a6x2"]),     # (6,1)
        helper.make_node("Less", ["a6x2", "n"], ["top_b"]),      # (6,1) bool
        helper.make_node("Cast", ["top_b"], ["top"], to=TensorProto.FLOAT16),
        helper.make_node("Less", ["a6c", "n"], ["inn_b"]),       # (6,1) bool
        helper.make_node("Cast", ["inn_b"], ["inn_c"], to=TensorProto.FLOAT16),
        helper.make_node("Sub", ["inn_c", "top"], ["bot"]),      # (6,1)
        helper.make_node("Concat", ["top", "bot"], ["QR"], axis=1),  # (6,2)
        helper.make_node("Transpose", ["QR"], ["QL"], perm=[1, 0]),  # (2,6)
        helper.make_node("MatMul", ["QR", "C2"], ["QC"]),        # (6,2)
        helper.make_node("MatMul", ["QC", "QL"], ["Co"]),        # (6,6)
        # mask8
        helper.make_node("Slice", ["idx2", "s22", "e88", "ax01"], ["sidx"]),
        helper.make_node("Equal", ["sidx", "eight"], ["mask8_b"]),
        helper.make_node("Cast", ["mask8_b"], ["mask8"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["Co", "mask8"], ["field"]),     # (6,6)
        # valid = inn_c (6,1) * inn_r (1,6)
        helper.make_node("Reshape", ["inn_c", "sh16"], ["inn_r"]),   # (1,6)
        helper.make_node("Mul", ["inn_c", "inn_r"], ["valid"]),  # (6,6)
        helper.make_node("Cast", ["valid"], ["valid_b"], to=TensorProto.BOOL),
        helper.make_node("Where", ["valid_b", "field", "neg1"], ["fieldS"]),
        helper.make_node("Reshape", ["fieldS", "sh1166"], ["fieldS4"]),  # (1,1,6,6)
        helper.make_node("Equal", ["fieldS4", "rng"], ["out6_b"]),  # (1,10,6,6) bool
        helper.make_node("Cast", ["out6_b"], ["out6"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["out6", "pads", "padzero"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t183_quadrant",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
