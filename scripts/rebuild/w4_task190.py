#!/usr/bin/env python3
"""Task 190 minimal rebuild: diagonal rays from antenna stubs.

Rule (verified 266/266 in numpy): input is a single-color shape on 10x10 =
a 2x2 block plus 1-3 "antenna" stub pixels, each sitting diagonally adjacent
to a corner of the block. The output keeps the input and, for every antenna,
draws a diagonal ray from the antenna outward (away from the block) to the
grid edge.

Mechanical (Conv-friendly) form:
  M  = mask of colored cells.
  nb = 3x3 box count of M.  Antenna A = M & (nb == 2)  (cell + one neighbor).
  For each of the 4 diagonal directions d, seed_d = A & shift(M, d)  (the
  block corner lies one step back). fill_d = diagonal propagation of seed_d
  in direction d. F = M | union_d fill_d. Output color = the shape's color.

Graph (opset 12), works in the 10x10 grid region then pads to 30x30:
  g      = Slice(input, 10x10)                       (1,10,10,10) f32
  M      = ReduceSum(g[:,1:])                         (1,1,10,10)  mask
  nb     = Conv(M, ones3x3, pad1)                     (1,1,10,10)
  A      = Where(nb==2, M, 0)                         (1,1,10,10)
  Msh    = Conv(M, shift4, pad1)                      (1,4,10,10)  M shifted per dir
  seed   = A * Msh                                    (1,4,10,10)
  fill   = Conv(seed, diag4, group=4, pad9)           (1,4,10,10)
  Fany   = ReduceMax(fill)                            (1,1,10,10)
  F      = Max(M, Fany)                               (1,1,10,10)
  cval   = ReduceSum(ReduceMax(g)*idx)                (1,1,1,1)    shape color
  code10 = Where(F>0, cval, 0)                        (1,1,10,10)
  code   = Pad(code10 -> 30x30, value 255)            (1,1,30,30)
  output = Equal(code, [0..9])                        (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task190.onnx"
TASK = 190
DIRS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def build():
    f16 = TensorProto.FLOAT16
    # diagonal fill kernels (4,1,19,19): out[p] = sum_{k>=0} seed[p - k*d]
    K = 19
    cen = 9
    diag = np.zeros((4, 1, K, K), np.float16)
    for di, (dr, dc) in enumerate(DIRS):
        for k in range(10):
            diag[di, 0, cen - k * dr, cen - k * dc] = 1.0
    # shift kernels (4,1,3,3): out[p] = M[p - d]  (conv samples in[p+o], o=-d)
    shift = np.zeros((4, 1, 3, 3), np.float16)
    for di, (dr, dc) in enumerate(DIRS):
        shift[di, 0, 1 - dr, 1 - dc] = 1.0
    ones3 = np.ones((1, 1, 3, 3), np.float16)
    idx10 = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "g0"),
        numpy_helper.from_array(np.array([1, 10, 10], np.int64), "g1"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axc23"),
        numpy_helper.from_array(np.array(1.0, np.float16), "onef"),
        numpy_helper.from_array(ones3, "Wbox"),
        numpy_helper.from_array(shift, "Wshift"),
        numpy_helper.from_array(diag, "Wdiag"),
        numpy_helper.from_array(np.array(2.0, np.float16), "two"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(idx10, "idx10"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64),
                                "pads"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1),
                                "rngu"),
        numpy_helper.from_array(np.array(0, np.uint8), "zerou"),
    ]
    nodes = [
        # colored mask in grid region: M = 1 - bg(ch0)  (padding excluded)
        helper.make_node("Slice", ["input", "g0", "g1", "axc23"], ["bg"]),
        helper.make_node("Cast", ["bg"], ["bgh"], to=f16),
        helper.make_node("Sub", ["onef", "bgh"], ["M"]),
        # 3x3 box count -> antenna A = M & (count == 2)
        helper.make_node("Conv", ["M", "Wbox"], ["nb"], pads=[1, 1, 1, 1]),
        helper.make_node("Equal", ["nb", "two"], ["isant"]),
        helper.make_node("Where", ["isant", "M", "zero"], ["A"]),
        # directional shifts of M, then seeds
        helper.make_node("Conv", ["M", "Wshift"], ["Msh"], pads=[1, 1, 1, 1]),
        helper.make_node("Mul", ["A", "Msh"], ["seed"]),
        # diagonal propagation, grouped per direction
        helper.make_node("Conv", ["seed", "Wdiag"], ["fill"],
                         pads=[9, 9, 9, 9], group=4),
        helper.make_node("ReduceMax", ["fill"], ["Fany"], axes=[1], keepdims=1),
        helper.make_node("Max", ["M", "Fany"], ["F"]),
        # shape color value (scalar): sum_c c * present[c]
        helper.make_node("ReduceMax", ["input"], ["pres"], axes=[2, 3],
                         keepdims=1),
        helper.make_node("Mul", ["pres", "idx10"], ["presv"]),
        helper.make_node("ReduceSum", ["presv"], ["cvalf"], axes=[1],
                         keepdims=1),
        helper.make_node("Cast", ["cvalf"], ["cval"], to=TensorProto.UINT8),
        # code map: color where filled, 0 elsewhere in grid, 255 outside
        helper.make_node("Greater", ["F", "zero"], ["Fb"]),
        helper.make_node("Where", ["Fb", "cval", "zerou"], ["code10"]),
        helper.make_node("Pad", ["code10", "pads", "sent"], ["code"]),
        helper.make_node("Equal", ["code", "rngu"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t190_diag_rays",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
