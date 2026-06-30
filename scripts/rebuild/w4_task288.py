#!/usr/bin/env python3
"""Task 288 minimal rebuild: two diagonal C-rays above a 2-row pyramid.

Rule (verified 267/267 in numpy): the input is a centered 2-row "pyramid".
Bottom row r=H-1 is  B*L  C*(W-2L)  B*L  (border color B, special color C, L>=1).
Step row r=H-2 is the B-block over the C columns. C is the minority nonzero
color (C count = W-2L < B count = W). Output draws two diagonal rays of color C
from the C-block's top corners upward-outward:
  left  ray on anti-diagonal  r - c = H - L - 2  (up-left)
  right ray on      diagonal  r + c = H + W - L - 3  (up-right)
A cell is recolored to C iff it is currently color 0, lies on one of those two
diagonals, and is above the pyramid (r <= H-3). Everything else is unchanged.

Derived scalars (all from global reductions over the padded 30x30 one-hot):
  H = #rows with any present cell, W = #cols with any present cell
  NZsum = total nonzero-color cells = 2W - 2L  =>  L = W - NZsum/2
  klft = H - L - 2 ,  krgt = H + W - L - 3
  C = argmin over nonzero, color>0 channel counts (minority color)

Graph (opset 12). Intermediates are tiny (a few 30x30 bool + one 30x30 uint8
colorcode); the (1,10,30,30) output is FREE. Cost is dominated by the small
constant initializers.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task288.onnx"
TASK = 288
H = W = 30


def build():
    ri = np.arange(H, dtype=np.float32).reshape(1, 1, H, 1)        # row index
    ci = np.arange(W, dtype=np.float32).reshape(1, 1, 1, W)        # col index
    rmc = (ri - ci).astype(np.float32)                            # (1,1,30,30)
    rpc = (ri + ci).astype(np.float32)
    rmc = np.broadcast_to(rmc, (1, 1, H, W)).copy()
    rpc = np.broadcast_to(rpc, (1, 1, H, W)).copy()

    init = [
        # for minority-color ArgMin: bump color0 and absent colors to a big value
        numpy_helper.from_array(
            np.array([1e9, 0, 0, 0, 0, 0, 0, 0, 0, 0], np.float32), "zbump"),
        numpy_helper.from_array(np.array(1e9, np.float32), "big"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(np.array(3.0, np.float32), "three"),
        numpy_helper.from_array(
            np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1), "ch1_10u"),
        numpy_helper.from_array(np.array(1, np.int64), "one64"),
        numpy_helper.from_array(
            np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1), "ckernel"),
        numpy_helper.from_array(ri.astype(np.float32), "ri"),       # (1,1,30,1)
        numpy_helper.from_array(rmc, "rmc"),
        numpy_helper.from_array(rpc, "rpc"),
    ]

    nodes = [
        # --- C = minority nonzero color ---
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),               # (10,) f32
        helper.make_node("Add", ["cnt", "zbump"], ["cntb"]),        # color0 huge
        # absent colors (cnt==0) -> huge
        helper.make_node("Equal", ["cnt", "zero"], ["absent"]),
        helper.make_node("Where", ["absent", "big", "cntb"], ["cntm"]),
        helper.make_node("ArgMin", ["cntm"], ["Cidx"],
                         axis=0, keepdims=0),                       # () int64

        # --- colorcode+present in one Conv: kernel [1..10] => color+1, pad=0 ---
        helper.make_node("Conv", ["input", "ckernel"], ["orig"]),  # (1,1,30,30) f32
        helper.make_node("Greater", ["orig", "half"], ["presentb"]),
        # H, W from present rows/cols
        helper.make_node("ReduceMax", ["orig"], ["rowmaxf"],
                         axes=[3], keepdims=1),                     # (1,1,30,1)
        helper.make_node("Greater", ["rowmaxf", "half"], ["rowmaxb"]),
        helper.make_node("Cast", ["rowmaxb"], ["rowmax"], to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", ["rowmax"], ["Hs"], keepdims=0),  # H
        helper.make_node("ReduceMax", ["orig"], ["colmaxf"],
                         axes=[2], keepdims=1),                     # (1,1,1,30)
        helper.make_node("Greater", ["colmaxf", "half"], ["colmaxb"]),
        helper.make_node("Cast", ["colmaxb"], ["colmax"], to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", ["colmax"], ["Ws"], keepdims=0),  # W
        # NZsum = sum of nonzero-color channels = total - color0
        helper.make_node("ReduceSum", ["input"], ["tot"], keepdims=0),
        helper.make_node("Slice", ["cnt", "z0", "z1"], ["c0"]),    # cnt[0:1]
        helper.make_node("ReduceSum", ["c0"], ["c0s"], keepdims=0),
        helper.make_node("Sub", ["tot", "c0s"], ["nzsum"]),        # NZsum
        helper.make_node("Div", ["nzsum", "two"], ["half_nz"]),
        helper.make_node("Sub", ["Ws", "half_nz"], ["Ls"]),        # L = W - NZ/2

        # --- diagonal constants ---
        # klft = H - L - 2
        helper.make_node("Sub", ["Hs", "Ls"], ["hl"]),
        helper.make_node("Sub", ["hl", "two"], ["klft"]),
        # krgt = H + W - L - 3
        helper.make_node("Add", ["Hs", "Ws"], ["hw"]),
        helper.make_node("Sub", ["hw", "Ls"], ["hwl"]),
        helper.make_node("Sub", ["hwl", "three"], ["krgt"]),

        # --- ray mask M (1,1,30,30) bool ---
        helper.make_node("Equal", ["rmc", "klft"], ["dleft"]),
        helper.make_node("Equal", ["rpc", "krgt"], ["drgt"]),
        helper.make_node("Or", ["dleft", "drgt"], ["diag"]),
        # above pyramid: r <= H-3  <=>  r < H-2  <=> ri < (H-2)
        helper.make_node("Sub", ["Hs", "two"], ["hm2"]),
        helper.make_node("Less", ["ri", "hm2"], ["above"]),        # (1,1,30,1)
        helper.make_node("And", ["diag", "above"], ["da"]),
        helper.make_node("And", ["da", "presentb"], ["M"]),        # (1,1,30,30)

        # --- colorcode (1,1,30,30) uint8: code = color+1 (orig), pad = 0 ---
        helper.make_node("Cast", ["orig"], ["code0"], to=TensorProto.UINT8),
        # ray cells -> color C+1
        helper.make_node("Add", ["Cidx", "one64"], ["Cp1"]),
        helper.make_node("Cast", ["Cp1"], ["Cu"], to=TensorProto.UINT8),
        helper.make_node("Where", ["M", "Cu", "code0"], ["code"]),

        # --- output: channel ch fires iff code == ch+1  (pad code 0 -> none) ---
        helper.make_node("Equal", ["code", "ch1_10u"], ["output"]),
    ]

    # extra slice index initializers
    init += [
        numpy_helper.from_array(np.array([0], np.int64), "z0"),
        numpy_helper.from_array(np.array([1], np.int64), "z1"),
    ]

    graph = helper.make_graph(
        nodes, "t288_rays",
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
