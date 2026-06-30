#!/usr/bin/env python3
"""Task 380 minimal rebuild (family=geometry / rot90 CCW).

Rule (verified 267/267 in numpy):
  Output = np.rot90(input)  (counter-clockwise 90 degrees).  Every grid is 3x3.
  rot90_ccw == transpose(fliplr(x)).  On the one-hot (1,10,30,30) tensor:
    1. Slice spatial: crop rows [0:3] (axis2) AND fliplr cols [2..0 rev] (axis3)
       in ONE Slice -> (1,10,3,3) fp32 (the content is always exactly 3x3);
    2. Cast to uint8 so the remaining intermediates are 1-byte (memory golf);
    3. Transpose the two spatial axes (perm 0,1,3,2) -> rot90'd 3x3;
    4. Pad back to (1,10,30,30) with 0 -> output (uint8; output tensor is FREE).
  One-hot values are 0/1; the harness thresholds output>0, so uint8 is fine and
  the 0 pad region stays <=0 everywhere outside the 3x3 grid.

Cost: intermediates = fl(fp32 1*10*3*3*4=360) + casted(uint8 90) + tr(uint8 90)
= 540 mem; params = slice arrays(8) + pads(8) + padval(1) = 17; cost 557.
Beats the base Slice->Transpose->Pad fp32 graph (mem 720, params 8, cost 728).

Graph (opset 11, ir 8): Slice -> Cast -> Transpose -> Pad.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task380.onnx"
TASK = 380


def build():
    init = [
        # one Slice: crop rows[0:3] (axis2,step1) AND fliplr cols[2..0 rev] (axis3,step-1)
        numpy_helper.from_array(np.array([0, 2], np.int64), "sstart"),
        numpy_helper.from_array(np.array([3, -100], np.int64), "send"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "sax"),
        numpy_helper.from_array(np.array([1, -1], np.int64), "sstep"),
        # pad (1,10,3,3)->(1,10,30,30): pads = begins(4)+ends(4)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sstart", "send", "sax", "sstep"], ["fl"]),  # (1,10,3,3) fp32
        helper.make_node("Cast", ["fl"], ["flu"], to=TensorProto.UINT8),  # (1,10,3,3) uint8
        helper.make_node("Transpose", ["flu"], ["tr"], perm=[0, 1, 3, 2]),  # (1,10,3,3) rot90 uint8
        # Pad with default constant_value (0) -> no padval initializer (saves 1 param)
        helper.make_node("Pad", ["tr", "pads"], ["output"]),  # uint8, FREE output
    ]
    graph = helper.make_graph(
        nodes, "t380_rot90",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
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
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
