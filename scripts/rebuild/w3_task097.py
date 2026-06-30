#!/usr/bin/env python3
"""Task 97 minimal rebuild: delete isolated colored cells.

Rule (verified 267/267 in numpy): exactly one nonzero color per grid; a colored
cell is kept iff it has at least one nonzero 8-neighbor, otherwise set to 0.
Background and deleted cells -> 0; kept cells keep their color. Max grid 20x20.

Graph (opset 12). Work on a 20x20 crop, decode to (1,10,30,30) bool (output FREE).
  cidx  = Conv1x1(input, w=[0..9])      (1,1,30,30) f32  color-index plane
  pres  = Conv1x1(input, w=[0,1..1])    (1,1,30,30) f32  presence (1 if colored)
  c20   = Slice(cidx, 0:20,0:20)        (1,1,20,20) f32
  p20   = Slice(pres, 0:20,0:20)        (1,1,20,20) f32
  nb    = Conv3x3(p20, ring, pads=1)    (1,1,20,20) f32  8-neighbor count
  colored = Greater(p20, 0.5)           (1,1,20,20) bool
  hasnb   = Greater(nb, 0.5)            (1,1,20,20) bool
  keep    = And(colored, hasnb)         (1,1,20,20) bool  kept colored cell
  cm1   = Cast(c20 - 1 -> uint8)        (1,1,20,20) uint8 color-1 (only used where keep)
  M0    = Where(keep, cm1, 200)         (1,1,20,20) uint8 (200=in-grid background)
  Mp    = Pad(M0, [0..,10,10], 201)     (1,1,30,30) uint8 (201=outside sentinel)
  out   = Equal(Mp, rng[200,0..8])      (1,10,30,30) bool  FREE output
ch0 fires at Mp==200 (background/deleted); ch_{k+1} fires at Mp==k (kept color k+1).
Outside the 20x20 crop Mp==201 matches nothing -> all channels off (correct padding).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task097.onnx"
TASK = 97
S = 20  # crop size (max grid 20x20)


def build():
    ring = np.ones((1, 1, 3, 3), np.float32)
    ring[0, 0, 1, 1] = 0.0  # 8-neighbor ring (exclude center)
    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "w_idx"),
        numpy_helper.from_array(ring, "w_ring"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "starts"),
        numpy_helper.from_array(np.array([S, S], np.int64), "ends"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "axes"),
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "starts0"),
        numpy_helper.from_array(np.array([1, S, S], np.int64), "ends0"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes0"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(200, np.uint8), "bg"),
        numpy_helper.from_array(np.array(201, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - S, 30 - S], np.int64), "pads"),
        numpy_helper.from_array(
            np.array([200] + list(range(1, 10)), np.uint8).reshape(1, 10, 1, 1),
            "rng"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w_idx"], ["cidx"]),
        helper.make_node("Slice", ["cidx", "starts", "ends", "axes"], ["c20"]),
        helper.make_node("Slice", ["input", "starts0", "ends0", "axes0"], ["bg0"]),
        helper.make_node("Conv", ["c20", "w_ring"], ["nb"], pads=[1, 1, 1, 1]),
        helper.make_node("Greater", ["c20", "half"], ["colored"]),
        helper.make_node("Greater", ["nb", "half"], ["hasnb"]),
        helper.make_node("Greater", ["bg0", "half"], ["bgmask"]),
        helper.make_node("Or", ["bgmask", "colored"], ["inb"]),
        helper.make_node("And", ["colored", "hasnb"], ["keep"]),
        helper.make_node("Cast", ["c20"], ["cidx8"], to=TensorProto.UINT8),
        helper.make_node("Where", ["inb", "bg", "sent"], ["bgsel"]),
        helper.make_node("Where", ["keep", "cidx8", "bgsel"], ["M0"]),
        helper.make_node("Pad", ["M0", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t097_deisolate",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
