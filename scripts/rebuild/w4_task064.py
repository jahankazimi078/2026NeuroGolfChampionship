#!/usr/bin/env python3
"""Task 064 minimal rebuild: dots shoot rays to a rectangle.

Rule (verified 267/267 in numpy): grid has a background colour (most frequent),
one solid filled rectangle (>=3x3, a non-bg colour whose cells form a block),
and scattered single "dot" cells of the remaining non-bg colour. Each dot that
is aligned with the rectangle's column span (resp. row span) draws a line in
its own colour from the dot up to the near edge of the rectangle (vertically,
resp. horizontally). Dots not aligned with the rectangle stay unchanged.

Vectorised, one-hot tensor form:
  - bg   = argmax channel count.
  - rect = non-bg channel with the most orthogonally-adjacent same-colour pairs
           (a solid block has many; isolated/loosely-clustered dots have few);
           dot = the other non-bg channel.
  - rect column/row spans + strict above/below/left/right masks (CumSum==0);
    cumulative dot presence per direction (CumSum>0); a cell fills iff it is in
    a rect column (resp. row), strictly on one side of the rect, and a dot lies
    between it and the rect.
  - output one-hot = Where(fill, channel==dot, input): fill cells switch to the
    dot channel, everything else copies the input. Pad cells never fill, so they
    stay all-zero (all channels <=0). Output bool tensor is FREE.

Memory golf: adjacency in bool, dot cumsum in fp16, no integer colour map.
Opset 12 / ir_version 8.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task064.onnx"
TASK = 64


def build():
    init = [
        numpy_helper.from_array(np.arange(10, dtype=np.int32), "ar10"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.int32).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(np.array(-1e9, np.float32), "neg"),
        numpy_helper.from_array(np.array(1, np.int64), "ax1"),
        numpy_helper.from_array(np.array(2, np.int64), "ax2"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zf"),
        numpy_helper.from_array(np.arange(30, dtype=np.float16), "idx"),  # (30,) f16
        numpy_helper.from_array(np.array(1.0, np.float16), "one1f"),
        numpy_helper.from_array(np.array(100.0, np.float16), "big"),
        numpy_helper.from_array(np.array(1.0, np.float16), "onef"),
        numpy_helper.from_array(np.array(4.0, np.float32), "four"),
    ]

    nodes = [
        # ---- bg ----
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),
        helper.make_node("ArgMax", ["cnt"], ["bg64"], axis=0, keepdims=0),
        helper.make_node("Cast", ["bg64"], ["bg"], to=TensorProto.INT32),
        # ---- rect: non-bg channel whose bounding box is solid (area==count)
        #      and count>=4. All intermediates are tiny (1,10,30)/(10,). ----
        helper.make_node("ReduceMax", ["input"], ["rowpf"], axes=[3], keepdims=0),  # (1,10,30)
        helper.make_node("ReduceMax", ["input"], ["colpf"], axes=[2], keepdims=0),
        helper.make_node("Cast", ["rowpf"], ["rowp"], to=TensorProto.FLOAT16),  # (1,10,30) f16
        helper.make_node("Cast", ["colpf"], ["colp"], to=TensorProto.FLOAT16),
        # rmax = max(rowp*idx); rmin = min(rowp*idx + (1-rowp)*100)
        helper.make_node("Mul", ["rowp", "idx"], ["ri"]),                  # (1,10,30) f16
        helper.make_node("ReduceMax", ["ri"], ["rmax"], axes=[2], keepdims=0),  # (1,10)
        helper.make_node("Sub", ["one1f", "rowp"], ["rowq"]),
        helper.make_node("Mul", ["rowq", "big"], ["rowqb"]),
        helper.make_node("Add", ["ri", "rowqb"], ["rilo"]),
        helper.make_node("ReduceMin", ["rilo"], ["rmin"], axes=[2], keepdims=0),
        helper.make_node("Mul", ["colp", "idx"], ["ci"]),
        helper.make_node("ReduceMax", ["ci"], ["cmax"], axes=[2], keepdims=0),
        helper.make_node("Sub", ["one1f", "colp"], ["colq"]),
        helper.make_node("Mul", ["colq", "big"], ["colqb"]),
        helper.make_node("Add", ["ci", "colqb"], ["cilo"]),
        helper.make_node("ReduceMin", ["cilo"], ["cmin"], axes=[2], keepdims=0),
        helper.make_node("Sub", ["rmax", "rmin"], ["dh0"]),
        helper.make_node("Add", ["dh0", "onef"], ["dh"]),
        helper.make_node("Sub", ["cmax", "cmin"], ["dw0"]),
        helper.make_node("Add", ["dw0", "onef"], ["dw"]),
        helper.make_node("Mul", ["dh", "dw"], ["area12"]),                 # (1,10) f16
        helper.make_node("Squeeze", ["area12"], ["areah"], axes=[0]),      # (10,) f16
        helper.make_node("Cast", ["areah"], ["area"], to=TensorProto.FLOAT),  # (10,) f32
        # solid = (area==cnt) & (cnt>=4)
        helper.make_node("Equal", ["area", "cnt"], ["issolid"]),           # bool (10,)
        helper.make_node("GreaterOrEqual", ["cnt", "four"], ["big4"]),
        helper.make_node("And", ["issolid", "big4"], ["solid"]),
        # score = cnt where solid else -1
        helper.make_node("Where", ["solid", "cnt", "neg"], ["adj"]),       # (10,) f32
        helper.make_node("Equal", ["ar10", "bg"], ["bgmask"]),
        helper.make_node("Where", ["bgmask", "neg", "adj"], ["adj2"]),
        helper.make_node("ArgMax", ["adj2"], ["rect64"], axis=0, keepdims=0),
        helper.make_node("Cast", ["rect64"], ["rect"], to=TensorProto.INT32),
        # ---- dot = remaining non-bg, non-rect ----
        helper.make_node("Equal", ["ar10", "rect"], ["rmsk"]),
        helper.make_node("Or", ["bgmask", "rmsk"], ["brmask"]),
        helper.make_node("Where", ["brmask", "neg", "cnt"], ["cnt2"]),
        helper.make_node("ArgMax", ["cnt2"], ["dot"], axis=0, keepdims=0),  # i64
        # ---- spatial masks ----
        helper.make_node("Gather", ["input", "dot"], ["dmask"], axis=1),  # (1,30,30)
        # rect row/col spans reuse rowpf/colpf (1,10,30): gather rect channel
        helper.make_node("Gather", ["rowpf", "rect64"], ["rrows"], axis=1),  # (1,30)
        helper.make_node("Gather", ["colpf", "rect64"], ["rcols"], axis=1),  # (1,30)
        helper.make_node("CumSum", ["rrows", "ax1"], ["crows"]),
        helper.make_node("CumSum", ["rrows", "ax1"], ["crowsR"], reverse=1),
        helper.make_node("CumSum", ["rcols", "ax1"], ["ccols"]),
        helper.make_node("CumSum", ["rcols", "ax1"], ["ccolsR"], reverse=1),
        helper.make_node("Equal", ["crows", "zf"], ["above"]),    # (1,30)
        helper.make_node("Equal", ["crowsR", "zf"], ["below"]),
        helper.make_node("Equal", ["ccols", "zf"], ["left"]),
        helper.make_node("Equal", ["ccolsR", "zf"], ["right"]),
        helper.make_node("CumSum", ["dmask", "ax1"], ["dct"]),    # rows axis -> (1,30,30)
        helper.make_node("CumSum", ["dmask", "ax1"], ["dcb"], reverse=1),
        helper.make_node("CumSum", ["dmask", "ax2"], ["dcl"]),    # cols axis
        helper.make_node("CumSum", ["dmask", "ax2"], ["dcr"], reverse=1),
        helper.make_node("Greater", ["dct", "zf"], ["dt"]),       # (1,30,30) bool
        helper.make_node("Greater", ["dcb", "zf"], ["db"]),
        helper.make_node("Greater", ["dcl", "zf"], ["dl"]),
        helper.make_node("Greater", ["dcr", "zf"], ["dr"]),
        helper.make_node("Greater", ["rcols", "zf"], ["rcolb"]),  # (1,30)
        helper.make_node("Greater", ["rrows", "zf"], ["rrowb"]),
        # reshape direction vectors to broadcast against (1,30,30): rows->axis1, cols->axis2
        helper.make_node("Unsqueeze", ["rcolb"], ["rcol2"], axes=[1]),   # (1,1,30) col span
        helper.make_node("Unsqueeze", ["rrowb"], ["rrow2"], axes=[2]),   # (1,30,1) row span
        helper.make_node("Unsqueeze", ["above"], ["above2"], axes=[2]),  # (1,30,1)
        helper.make_node("Unsqueeze", ["below"], ["below2"], axes=[2]),
        helper.make_node("Unsqueeze", ["left"], ["left2"], axes=[1]),    # (1,1,30)
        helper.make_node("Unsqueeze", ["right"], ["right2"], axes=[1]),
        helper.make_node("And", ["dt", "rcol2"], ["va1"]),
        helper.make_node("And", ["va1", "above2"], ["vfa"]),
        helper.make_node("And", ["db", "rcol2"], ["vb1"]),
        helper.make_node("And", ["vb1", "below2"], ["vfb"]),
        helper.make_node("And", ["dl", "rrow2"], ["hl1"]),
        helper.make_node("And", ["hl1", "left2"], ["hfl"]),
        helper.make_node("And", ["dr", "rrow2"], ["hr1"]),
        helper.make_node("And", ["hr1", "right2"], ["hfr"]),
        helper.make_node("Or", ["vfa", "vfb"], ["f1"]),
        helper.make_node("Or", ["hfl", "hfr"], ["f2"]),
        helper.make_node("Or", ["f1", "f2"], ["fill"]),                 # (30,30) bool
        # ---- one-hot output ----
        helper.make_node("Cast", ["dot"], ["dot32"], to=TensorProto.INT32),
        helper.make_node("Equal", ["rng", "dot32"], ["chdotb"]),        # (1,10,1,1) bool
        helper.make_node("Cast", ["chdotb"], ["chdot"], to=TensorProto.FLOAT),
        helper.make_node("Reshape", ["fill", "fshp"], ["fill4"]),       # (1,1,30,30)
        helper.make_node("Where", ["fill4", "chdot", "input"], ["output"]),  # (1,10,30,30) FREE
    ]

    init.append(numpy_helper.from_array(np.array([1, 1, 30, 30], np.int64), "fshp"))

    graph = helper.make_graph(
        nodes, "t064_rays",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
