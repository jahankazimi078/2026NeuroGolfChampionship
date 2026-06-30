#!/usr/bin/env python3
"""Task 051 minimal rebuild: arrowhead ray.

Rule (verified 265/265 strict full-tensor):
  The grid contains a solid triangular arrowhead (one "body" colour, count>=5)
  with a single differently-colored "tip" cell (the unique colour whose count==1)
  sitting at the centre of the arrowhead's base. A ray of the tip colour is drawn
  from the tip, along the arrow's axis, toward the body centroid (i.e. toward the
  apex), filling every EMPTY in-grid cell on that half-line out to the grid edge.

Tensor algorithm (every heavy tensor is 1x1x30x30; one-hot output is FREE):
  colormap = Conv(input, w=[0..9])          colour value per cell (0 = empty/pad)
  present  = ReduceSum(input, ch)            in-grid mask
  occ      = colormap > 0                    occupied by a colour 1..9
  cnt_c    = ReduceSum(input, hw)            ; smask = (cnt==1) -> tip colour sel
  tipcolor = sum_c c * smask_c
  T        = (colormap == tipcolor) & occ    tip-cell mask (single 1)
  tr,tc    = sum(T*ROW), sum(T*COL)
  Vr=sum(occ*(ROW-tr)), Vc=sum(occ*(COL-tc)) body-centroid offset
  horiz    = |Vc| > |Vr| ; dr=sign(Vr)*vert ; dc=sign(Vc)*horiz
  online   = (row==tr & horiz) | (col==tc & vert)
  proj     = (ROW-tr)*dr + (COL-tc)*dc ; half = proj >= 0
  ray      = half & online & (occ==0) & present
  label    = where(ray, tipcolor, where(present, colormap, SENT))
  output   = Equal(label, [0..9])            (free one-hot)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task051.onnx"
TASK = 51
SENT = 99.0


def build():
    ROW = np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1)
    COL = np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30)
    CW = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # conv weight
    RNG = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # one-hot range
    init = [
        numpy_helper.from_array(ROW, "ROW"),
        numpy_helper.from_array(COL, "COL"),
        numpy_helper.from_array(ROW.astype(np.float16), "ROW16"),
        numpy_helper.from_array(COL.astype(np.float16), "COL16"),
        numpy_helper.from_array(CW, "CW"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8)
                                .reshape(1, 10, 1, 1), "RNG"),
        numpy_helper.from_array(np.arange(10, dtype=np.float32)
                                .reshape(1, 10, 1, 1), "cvec"),
        numpy_helper.from_array(np.array(1.0, np.float32), "onef"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(np.array(SENT, np.uint8), "sent"),
    ]
    nodes = [
        # colour map (1,1,30,30): sum_c c * input_c
        helper.make_node("Conv", ["input", "CW"], ["colormap"]),
        # present, occ
        helper.make_node("ReduceSum", ["input"], ["present"],
                         axes=[1], keepdims=1),
        # tip colour
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[2, 3], keepdims=1),
        helper.make_node("Equal", ["cnt", "onef"], ["smaskb"]),
        helper.make_node("Cast", ["smaskb"], ["smask"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["smask", "cvec"], ["tcv"]),
        helper.make_node("ReduceSum", ["tcv"], ["tipcolor"], keepdims=1),
        # tip cell mask: colormap==tipcolor already isolates the tip (empty/pad
        # cells have colormap 0 < tipcolor>=1).  Cast straight to fp16 (the only
        # fp16 30x30 tensor; saves half the bytes vs float32).
        helper.make_node("Equal", ["colormap", "tipcolor"], ["eqb"]),
        helper.make_node("Cast", ["eqb"], ["T"], to=TensorProto.FLOAT16),
        # tip coords (reduce per-axis so products stay 1-D); ROW16/COL16 fp16
        helper.make_node("ReduceSum", ["T"], ["Trow"], axes=[3], keepdims=1),
        helper.make_node("ReduceSum", ["T"], ["Tcol"], axes=[2], keepdims=1),
        helper.make_node("Mul", ["Trow", "ROW16"], ["TR"]),
        helper.make_node("ReduceSum", ["TR"], ["tr16"], keepdims=1),
        helper.make_node("Mul", ["Tcol", "COL16"], ["TC"]),
        helper.make_node("ReduceSum", ["TC"], ["tc16"], keepdims=1),
        helper.make_node("Cast", ["tr16"], ["tr"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["tc16"], ["tc"], to=TensorProto.FLOAT),
        # centroid offsets (weighted by colormap; body colour dominates the sign).
        # Reduce per-axis first so products stay 1-D (no 30x30 float here).
        helper.make_node("Sub", ["ROW", "tr"], ["dRow"]),   # (1,1,30,1)
        helper.make_node("Sub", ["COL", "tc"], ["dCol"]),   # (1,1,1,30)
        helper.make_node("ReduceSum", ["colormap"], ["cmRow"],
                         axes=[3], keepdims=1),              # (1,1,30,1)
        helper.make_node("ReduceSum", ["colormap"], ["cmCol"],
                         axes=[2], keepdims=1),              # (1,1,1,30)
        helper.make_node("Mul", ["cmRow", "dRow"], ["occR"]),  # (1,1,30,1)
        helper.make_node("ReduceSum", ["occR"], ["Vr"], keepdims=1),
        helper.make_node("Mul", ["cmCol", "dCol"], ["occC"]),  # (1,1,1,30)
        helper.make_node("ReduceSum", ["occC"], ["Vc"], keepdims=1),
        helper.make_node("Abs", ["Vr"], ["aVr"]),
        helper.make_node("Abs", ["Vc"], ["aVc"]),
        helper.make_node("Greater", ["aVc", "aVr"], ["horizb"]),
        helper.make_node("Not", ["horizb"], ["vertb"]),
        helper.make_node("Cast", ["horizb"], ["horiz"], to=TensorProto.FLOAT),
        helper.make_node("Sub", ["onef", "horiz"], ["vert"]),
        helper.make_node("Sign", ["Vr"], ["sVr"]),
        helper.make_node("Sign", ["Vc"], ["sVc"]),
        helper.make_node("Mul", ["sVr", "vert"], ["dr"]),
        helper.make_node("Mul", ["sVc", "horiz"], ["dc"]),
        # 1-D half masks (no 30x30 proj): half along each axis
        helper.make_node("Mul", ["dRow", "dr"], ["pr"]),          # (1,1,30,1)
        helper.make_node("GreaterOrEqual", ["pr", "zerof"], ["halfRowb"]),
        helper.make_node("Mul", ["dCol", "dc"], ["pc"]),          # (1,1,1,30)
        helper.make_node("GreaterOrEqual", ["pc", "zerof"], ["halfColb"]),
        # online direction half-lines (broadcast 1-D, combine to 30x30 at the end)
        helper.make_node("Equal", ["ROW", "tr"], ["onrowb"]),     # (1,1,30,1)
        helper.make_node("Equal", ["COL", "tc"], ["oncolb"]),     # (1,1,1,30)
        # horizontal ray: row==tr & horiz & halfCol(col side)
        helper.make_node("And", ["onrowb", "horizb"], ["hz1"]),   # (1,1,30,1)
        helper.make_node("And", ["hz1", "halfColb"], ["hzray"]),  # (1,1,30,30)
        # vertical ray: col==tc & vert & halfRow(row side)
        helper.make_node("And", ["oncolb", "vertb"], ["vt1"]),    # (1,1,1,30)
        helper.make_node("And", ["vt1", "halfRowb"], ["vtray"]),  # (1,1,30,30)
        helper.make_node("Or", ["hzray", "vtray"], ["halfb"]),    # (1,1,30,30)
        # empty cell mask (colormap<=0), used with present to exclude pad
        helper.make_node("LessOrEqual", ["colormap", "zerof"], ["emptyb"]),
        helper.make_node("Greater", ["present", "zerof"], ["presentb"]),
        # ray = half-line & empty & in-grid
        helper.make_node("And", ["halfb", "emptyb"], ["r2"]),
        helper.make_node("And", ["r2", "presentb"], ["rayb"]),
        # label (uint8): pad -> SENT (no channel fires); ray -> tipcolor.
        helper.make_node("Cast", ["colormap"], ["cmU"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["tipcolor"], ["tipU"], to=TensorProto.UINT8),
        helper.make_node("Where", ["presentb", "cmU", "sent"], ["padded"]),
        helper.make_node("Where", ["rayb", "tipU", "padded"], ["label"]),
        # one-hot output (free)
        helper.make_node("Equal", ["label", "RNG"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t051_arrow_ray",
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
          f"cost={None if mem is None else mem + params} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
