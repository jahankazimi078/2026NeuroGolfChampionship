#!/usr/bin/env python3
"""Task 001 minimal rebuild: ARC self-fractal (3x3 -> 9x9).

Rule (verified 268/268 in numpy): the input is always 3x3. The output is 9x9,
laid out as a 3x3 grid of 3x3 blocks. Block (br,bc) equals a copy of the whole
input grid if input[br,bc] != 0 (background), else an all-zero block. Equivalent
to kron(input != 0, input). Background color 0 is a real output color (channel 0
set inside the 9x9 region, nothing set outside it).

Graph (opset 13), all intermediates uint8/bool except the 3x3 Conv output:
  X     = Slice(input, [0:3,0:3] on H,W)        (1,10,3,3) f32
  col3f = Conv(X, wcol=[0..9])                   (1,1,3,3) f32  color index 0..9
  col3  = Cast(col3f -> uint8)                   (1,1,3,3) u8
  colT  = Tile(col3, [1,1,3,3])                  (1,1,9,9) u8   block copy (col3[R%3,C%3])
  actB  = Cast(col3 -> bool)                     (1,1,3,3) bool active = color!=0
  aH    = Gather(actB, idxU, axis=2)             (1,1,9,3) bool upscale rows
  actU  = Gather(aH,   idxU, axis=3)             (1,1,9,9) bool upscale cols (act[R//3,C//3])
  M     = Where(actU, colT, 0)                   (1,1,9,9) u8   color where block active else 0
  oh9   = Equal(M, range[0..9] (1,10,1,1))       (1,10,9,9) bool one-hot
  out   = Pad(oh9, [..,21,21], False)            (1,10,30,30) bool (FREE output)
idxU = [0,0,0,1,1,1,2,2,2] expands each 3x3 cell into a 3x3 block (nearest
upscale by 3). Channel k fires where M==k inside the 9x9; Pad fills rest False.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task001.onnx"
TASK = 1


def build():
    wcol = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    idxU = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], np.int64)

    init = [
        numpy_helper.from_array(np.array([2, 3], np.int64), "axesHW"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "starts"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "ends"),
        numpy_helper.from_array(wcol, "wcol"),
        numpy_helper.from_array(np.array([1, 1, 3, 3], np.int64), "reps"),
        numpy_helper.from_array(idxU, "idxU"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), "pads"),
        numpy_helper.from_array(np.array(False), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "starts", "ends", "axesHW"], ["X"]),
        helper.make_node("Conv", ["X", "wcol"], ["col3f"]),
        helper.make_node("Cast", ["col3f"], ["col3"], to=TensorProto.UINT8),
        helper.make_node("Tile", ["col3", "reps"], ["colT"]),
        helper.make_node("Cast", ["col3"], ["actB"], to=TensorProto.BOOL),
        helper.make_node("Gather", ["actB", "idxU"], ["aH"], axis=2),
        helper.make_node("Gather", ["aH", "idxU"], ["actU"], axis=3),
        helper.make_node("Where", ["actU", "colT", "zero"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["oh9"]),
        helper.make_node("Pad", ["oh9", "pads", "padval"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t001_fractal",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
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
