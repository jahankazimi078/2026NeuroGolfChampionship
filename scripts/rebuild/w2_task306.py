#!/usr/bin/env python3
"""Task 306 minimal rebuild: replicate the single non-empty 9x9 pane into all panes.

Rule (verified 265/265 in numpy):
  Grid is always 19 rows.  Row 9 is a full 4-line; cols 9 (and 19 when W>=29) are
  full 4-columns.  This splits the grid into 9x9 panes at row-starts {0,10} and
  col-starts {0,10,20} (only the panes that fit inside W exist).  Exactly one pane
  is non-empty; its 9x9 pattern is copied into every pane.  The 4-lines are kept;
  content never uses color 4.

Graph (opset 12).  Work on a single colour-index value grid v (1,1,30,30):
  v        = Conv1x1(input, [0..9])  fp32 -> Cast fp16              colour index
  presentB = Cast(ReduceSum(input,axis1) -> BOOL)                  in-grid mask
  fold/tile (the fold matrices RF/TC read only pane rows/cols, never separators):
    foldr  = MatMul(RF , vf)     (1,1,9,30)    fold the two row-panes together
    pat    = MatMul(foldr, TCt)  (1,1,9,9)     fold the up-to-three col-panes
    trow   = MatMul(RFt, pat)    (1,1,30,9)    tile pattern down both row-panes
    tiled  = MatMul(trow, TC)    (1,1,30,30)   tile across all col-panes
  sep4     = Where(vf==4, 4, 0)                re-add the kept 4-lines
  full     = tiled + sep4
  gout     = Where(presentB, full, 99)         sentinel 99 outside the grid
  output   = Equal(gout, [0..9] (1,10,1,1))    one-hot decode (FREE bool output)

RF/RFt and TC/TCt are stored as 4-D (1,1,9,30)/(1,1,30,9) matmul operands so the
spatial work stays 4-D (no reshapes).  1080 matmul params total.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task306.onnx"
TASK = 306

FP16 = TensorProto.FLOAT16


def build():
    RF = np.zeros((9, 30), np.float16)          # row fold: panes start at 0,10
    for i in range(9):
        RF[i, i] = 1
        RF[i, 10 + i] = 1
    TC = np.zeros((9, 30), np.float16)          # col tile: panes start at 0,10,20
    for j in range(9):
        TC[j, j] = 1
        TC[j, 10 + j] = 1
        TC[j, 20 + j] = 1
    RF4 = RF.reshape(1, 1, 9, 30)
    RFt4 = RF.T.reshape(1, 1, 30, 9)
    TC4 = TC.reshape(1, 1, 9, 30)
    TCt4 = TC.T.reshape(1, 1, 30, 9)

    colvec = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # conv weight
    rng = np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1)     # decode consts

    init = [
        numpy_helper.from_array(colvec, "cw"),
        numpy_helper.from_array(RF4, "RF"),
        numpy_helper.from_array(RFt4, "RFt"),
        numpy_helper.from_array(TC4, "TC"),
        numpy_helper.from_array(TCt4, "TCt"),
        numpy_helper.from_array(np.array(4, np.float16), "four"),
        numpy_helper.from_array(np.array(99, np.float16), "sent"),
        numpy_helper.from_array(rng, "rng"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "cw"], ["v32"]),
        helper.make_node("Cast", ["v32"], ["vf"], to=FP16),
        helper.make_node("ReduceSum", ["input"], ["pre32"],
                         axes=[1], keepdims=1),
        helper.make_node("Cast", ["pre32"], ["presentB"],
                         to=TensorProto.BOOL),
        # fold then tile (fold matrices skip separator rows/cols automatically)
        helper.make_node("MatMul", ["RF", "vf"], ["foldr"]),
        helper.make_node("MatMul", ["foldr", "TCt"], ["pat"]),
        helper.make_node("MatMul", ["RFt", "pat"], ["trow"]),
        helper.make_node("MatMul", ["trow", "TC"], ["tiled"]),
        # re-add the color-4 separator lines: tiled is 0 on separator cells, so
        # painting 4 there (the only color-4 cells) reconstructs the 4-lines.
        helper.make_node("Equal", ["vf", "four"], ["is4"]),
        helper.make_node("Where", ["is4", "four", "tiled"], ["full"]),
        # sentinel 99 outside the grid -> pad cells never match a [0..9] decode
        helper.make_node("Where", ["presentB", "full", "sent"], ["gout"]),
        helper.make_node("Equal", ["gout", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t306_tile_panes",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
