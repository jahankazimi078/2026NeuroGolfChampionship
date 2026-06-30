#!/usr/bin/env python3
"""Task 010 minimal rebuild: rank bottom-anchored bars by height.

Rule (verified 265/265 in numpy on train+test+arc-gen): the input is a set of
vertical bars (columns of color 5), each bottom-anchored in a fixed 9x9 grid.
Recolor each bar by its rank among the bars by HEIGHT, descending: the tallest
bar -> color 1, next -> 2, etc. (heights are always distinct across examples).
Background stays 0. All inputs/outputs are 9x9.

For a bar in column c with height h(c): output color = 1 + #{columns c' : h(c') > h(c)}.

Graph (opset 12). All work done on a 9x9 region (grid is always anchored at the
top-left 9x9 of the 30x30 canvas), then padded with a -1 sentinel so the pad
region matches no channel index (all channels stay <=0 there).

  bar9 = Slice(input, ch5, rows0-9, cols0-9)         (1,1,9,9) f32  bar mask
  h    = ReduceSum(bar9, axis=2)                      (1,1,1,9) f32  height/col
  hc   = Reshape(h -> (9,1)) ; hr = Reshape(h ->(1,9))
  gt   = Greater(hc, hr)                              (9,9) bool  gt[a,b]=h_a>h_b
  cnt  = ReduceSum(Cast(gt), axis=0)                  (1,9) f32   #taller per col
  rank = cnt + 1                                      (1,1,1,9) f32
  cg   = rank * bar9                                  (1,1,9,9) f32  rank at bar, 0 else
  cgp  = Pad(cg, ...,-1)                              (1,1,30,30) f32  pad sentinel=-1
  out  = Equal(cgp, idx[0..9] (1,10,1,1))             (1,10,30,30) bool (FREE)

Channel 0 fires at in-grid background (cg==0); channel k>=1 fires at bar cells
of rank k (cg==k); pad region == -1 matches nothing -> all channels <=0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task010.onnx"
TASK = 10


def build():
    init = [
        numpy_helper.from_array(np.array([0, 5, 0, 0], np.int64), "starts"),
        numpy_helper.from_array(np.array([1, 6, 9, 9], np.int64), "ends"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "axes"),
        numpy_helper.from_array(np.array([9, 1], np.int64), "shc"),
        numpy_helper.from_array(np.array([1, 9], np.int64), "shr"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        # pad: pad channel axis after by 5 (-> 10 ch) and spatial after by 21
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 5, 21, 21], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padv"),
        numpy_helper.from_array(
            np.arange(5, dtype=np.uint8).reshape(1, 5, 1, 1), "idx"),
    ]
    nodes = [
        # slice channel 5, rows 0:9, cols 0:9 -> (1,1,9,9)
        helper.make_node("Slice", ["input", "starts", "ends", "axes"],
                         ["bar9"]),
        helper.make_node("ReduceSum", ["bar9"], ["h"], axes=[2], keepdims=1),
        helper.make_node("Reshape", ["h", "shc"], ["hc"]),
        helper.make_node("Reshape", ["h", "shr"], ["hr"]),
        helper.make_node("Greater", ["hc", "hr"], ["gt"]),
        helper.make_node("Cast", ["gt"], ["gtf"], to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", ["gtf"], ["cnt"], axes=[0], keepdims=1),
        helper.make_node("Add", ["cnt", "one"], ["rank"]),
        helper.make_node("Mul", ["rank", "bar9"], ["cgf"]),
        helper.make_node("Cast", ["cgf"], ["cg"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["cg", "idx"], ["oh9b"]),
        helper.make_node("Cast", ["oh9b"], ["oh9"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["oh9", "pads", "padv"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t010_bar_rank",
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
