#!/usr/bin/env python3
"""Task 137 minimal rebuild: concentric Chebyshev square rings.

Rule (verified 266/266 in numpy): the input has exactly three same-color dots
(color 1-9) evenly spaced along a diagonal with spacing d (d in 2..7).  The
center is the middle dot (r0,c0).  The output paints, in that color, every cell
whose Chebyshev distance to the center is a multiple of d:
    out(r,c) = color  iff  max(|r-r0|, |c-c0|) % d == 0   (clipped to the HxW grid)
everything else inside the grid is background (channel 0); the pad region (cells
outside the HxW grid) is all-zero.

Center / spacing come straight from the dot bounding box (3 evenly-spaced dots):
    r0=(rmin+rmax)/2, c0=(cmin+cmax)/2, d=(rmax-rmin)/2  (all integers).

Graph (opset 12).  Plan, keeping intermediates small:
  inside  = ReduceSum(input, axes=[1])              (1,30,30) f32  in-grid mask
  mc      = ReduceMax(input, axes=[3])              (1,10,30) f32  max over cols
  mr      = ReduceMax(input, axes=[2])              (1,10,30) f32  max over rows
  ms      = ReduceMax(input, axes=[2,3])            (1,10)    f32  per-channel max
  drow    = Slice(mc, 1:10, axis 1) -> ReduceMax    (1,30)         rows with a dot
  dcol    = Slice(mr, 1:10, axis 1) -> ReduceMax     (1,30)        cols with a dot
  rmax    = ReduceMax(rng*drow);   rmin = ReduceMin(rng*drow + BIG*(1-drow))
  cmax/cmin likewise from dcol
  r0=(rmin+rmax)/2  c0=(cmin+cmax)/2  d=(rmax-rmin)/2
  ar = |rng - r0| (30,1);  ac = |rng - c0| (1,30);  cheb = Max(ar,ac)  (30,30)
  ring = Equal(Mod(cheb, d), 0)                     (30,30) bool
  col  = 1 + ArgMax(Slice(ms,1:10))                 ()  scalar color index
  M    = Where(ring & inside, col, Where(inside,0,100))   (30,30) f32 label
  out  = Equal(M(1,1,30,30), arange(10)(1,10,1,1))  (1,10,30,30) bool  (FREE output)
Channel 0 fires where M==0 (in-grid, not a ring cell); channel col fires on ring
cells; sentinel 100 (pad) matches nothing so pad stays all-false.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task137.onnx"
TASK = 137


def build():
    rng = np.arange(30, dtype=np.float32)
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([10], np.int64), "i10"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(rng.reshape(1, 30), "rngr"),     # (1,30) for rows
        numpy_helper.from_array(rng.reshape(30, 1), "rngR"),     # (30,1) |r-r0|
        numpy_helper.from_array(rng.reshape(1, 30), "rngC"),     # (1,30) |c-c0|
        numpy_helper.from_array(np.array(1000.0, np.float32), "big"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(np.array(1.0, np.float32), "colbias"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(100.0, np.float32), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "rng10"),
    ]
    nodes = [
        # in-grid mask (1,30,30)
        helper.make_node("ReduceSum", ["input"], ["inside"],
                         axes=[1], keepdims=0),
        helper.make_node("Greater", ["inside", "zero"], ["insb"]),  # bool mask
        # per-channel reductions
        helper.make_node("ReduceMax", ["input"], ["mc"], axes=[3], keepdims=0),
        helper.make_node("ReduceMax", ["input"], ["mr"], axes=[2], keepdims=0),
        helper.make_node("ReduceMax", ["input"], ["ms"], axes=[2, 3],
                         keepdims=0),
        # rows/cols that contain a dot (channels 1-9)
        helper.make_node("Slice", ["mc", "i1", "i10", "ax1"], ["mc9"]),
        helper.make_node("ReduceMax", ["mc9"], ["drow"], axes=[1], keepdims=0),
        helper.make_node("Slice", ["mr", "i1", "i10", "ax1"], ["mr9"]),
        helper.make_node("ReduceMax", ["mr9"], ["dcol"], axes=[1], keepdims=0),
        # row extremes
        helper.make_node("Mul", ["rngr", "drow"], ["rw"]),         # (1,30)
        helper.make_node("ReduceMax", ["rw"], ["rmax"], keepdims=0),
        helper.make_node("Sub", ["one", "drow"], ["nrd"]),
        helper.make_node("Mul", ["nrd", "big"], ["nrdb"]),
        helper.make_node("Add", ["rw", "nrdb"], ["rwlo"]),
        helper.make_node("ReduceMin", ["rwlo"], ["rmin"], keepdims=0),
        # col extremes
        helper.make_node("Mul", ["rngr", "dcol"], ["cw"]),
        helper.make_node("ReduceMax", ["cw"], ["cmax"], keepdims=0),
        helper.make_node("Sub", ["one", "dcol"], ["ncd"]),
        helper.make_node("Mul", ["ncd", "big"], ["ncdb"]),
        helper.make_node("Add", ["cw", "ncdb"], ["cwlo"]),
        helper.make_node("ReduceMin", ["cwlo"], ["cmin"], keepdims=0),
        # center + spacing (scalars)
        helper.make_node("Add", ["rmin", "rmax"], ["rsum"]),
        helper.make_node("Div", ["rsum", "two"], ["r0"]),
        helper.make_node("Add", ["cmin", "cmax"], ["csum"]),
        helper.make_node("Div", ["csum", "two"], ["c0"]),
        helper.make_node("Sub", ["rmax", "rmin"], ["rspan"]),
        helper.make_node("Div", ["rspan", "two"], ["d"]),
        # chebyshev distance (30,30)
        helper.make_node("Sub", ["rngR", "r0"], ["dr"]),
        helper.make_node("Abs", ["dr"], ["adr"]),                  # (30,1)
        helper.make_node("Sub", ["rngC", "c0"], ["dc"]),
        helper.make_node("Abs", ["dc"], ["adc"]),                  # (1,30)
        helper.make_node("Max", ["adr", "adc"], ["cheb"]),         # (30,30)
        # ring = (cheb % d == 0)
        helper.make_node("Mod", ["cheb", "d"], ["rem"], fmod=1),
        helper.make_node("Equal", ["rem", "zero"], ["ring"]),      # (30,30) bool
        helper.make_node("And", ["ring", "insb"], ["ringi"]),      # (30,30) bool
        # color index 1..9
        helper.make_node("Slice", ["ms", "i1", "i10", "ax1"], ["ms9"]),
        helper.make_node("ArgMax", ["ms9"], ["cidx"], axis=1, keepdims=0),
        helper.make_node("Cast", ["cidx"], ["cidxf"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["cidxf", "colbias"], ["col"]),    # scalar color
        # label M and broadcast-equality output
        helper.make_node("Where", ["insb", "zero", "sent"], ["bgM"]),  # 0 in,100 out
        helper.make_node("Where", ["ringi", "col", "bgM"], ["M"]),     # (30,30)
        helper.make_node("Reshape", ["M", "m_shape"], ["M4"]),         # (1,1,30,30)
        helper.make_node("Equal", ["M4", "rng10"], ["output"]),        # (1,10,30,30)
    ]
    init.append(numpy_helper.from_array(
        np.array([1, 1, 30, 30], np.int64), "m_shape"))
    graph = helper.make_graph(
        nodes, "t137_chebrings",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
