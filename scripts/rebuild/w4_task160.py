#!/usr/bin/env python3
"""Task 160 minimal rebuild: 3x3 hollow ring -> plus (color 2).

Rule (verified 265/265 in numpy): every 3x3 hollow ring (the 8 border cells of a
3x3 block are color 1, center is 0) is replaced by a plus/cross of color 2 (corners
cleared to 0, cross drawn as 2); every other color-1 cell is copied. Inputs use only
colors 0 and 1; output uses 0,1,2. All examples are 10x10 (position-anchored family),
so we process a 10x10 crop and zero-pad back to 30x30 (pad region -> all channels 0).

Construction (work on 10x10 to keep intermediates tiny):
  M       = input channel 1 cropped to 10x10            (color-1 mask)
  centers = conv(M, RINGK) > 7.5    RINGK=[[1,1,1],[1,-9,1],[1,1,1]]
            (8 border ones + empty center -> sum 8; a filled center -> <=-1)
  dil[0]  = conv(centers, PLUSK)    cross dilation  -> C2 (color 2 plus)
  dil[1]  = conv(centers, FULLK)    3x3 dilation    -> ring block
  C1      = M AND NOT ring          (kept color 1)
  ch0     = NOT (C1 OR C2)          (color 0, only inside the 10x10 crop)
  output  = pad [ch0,C1,C2] to 10 channels and 30x30 with zeros (uint8).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task160.onnx"
TASK = 160


def build():
    F16 = np.float16
    RINGK = np.array([[1, 1, 1], [1, -9, 1], [1, 1, 1]], F16)
    PLUSK = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], F16)
    FULLK = np.ones((3, 3), F16)
    wdil = np.stack([PLUSK, FULLK]).reshape(2, 1, 3, 3).astype(F16)

    init = [
        numpy_helper.from_array(np.array([0, 1, 0, 0], np.int64), "s_m"),
        numpy_helper.from_array(np.array([1, 2, 10, 10], np.int64), "e_m"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "ax_m"),
        numpy_helper.from_array(RINGK.reshape(1, 1, 3, 3), "wring"),
        numpy_helper.from_array(wdil, "wdil"),
        numpy_helper.from_array(np.array(7.5, F16), "t75"),
        numpy_helper.from_array(np.array(0.5, F16), "t05"),
        numpy_helper.from_array(np.array([0], np.int64), "z0"),
        numpy_helper.from_array(np.array([1], np.int64), "o1"),
        numpy_helper.from_array(np.array([2], np.int64), "o2"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 7, 20, 20], np.int64), "pad_out"),
    ]
    nodes = [
        # crop color-1 mask to 10x10 and cast to fp16 (smaller conv tensors)
        helper.make_node("Slice", ["input", "s_m", "e_m", "ax_m"], ["Mf"]),
        helper.make_node("Cast", ["Mf"], ["M"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["M", "wring"], ["cring"], pads=[1, 1, 1, 1]),
        helper.make_node("Greater", ["cring", "t75"], ["centers"]),
        helper.make_node("Cast", ["centers"], ["cf"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["cf", "wdil"], ["dil"], pads=[1, 1, 1, 1]),
        helper.make_node("Greater", ["dil", "t05"], ["dpos"]),
        helper.make_node("Slice", ["dpos", "z0", "o1", "ax1"], ["C2"]),
        helper.make_node("Slice", ["dpos", "o1", "o2", "ax1"], ["ring"]),
        helper.make_node("Greater", ["M", "t05"], ["Mb"]),
        helper.make_node("Not", ["ring"], ["nring"]),
        helper.make_node("And", ["Mb", "nring"], ["C1"]),
        helper.make_node("Or", ["C1", "C2"], ["fg"]),
        helper.make_node("Not", ["fg"], ["ch0"]),
        helper.make_node("Concat", ["ch0", "C1", "C2"], ["c012b"], axis=1),
        helper.make_node("Cast", ["c012b"], ["c012"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["c012", "pad_out"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t160_ring2plus",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
