#!/usr/bin/env python3
"""Task 138 minimal rebuild (family=frame-crop + directional gravity fill).

Rule (verified 266/266 in numpy on train+test+arc-gen):

  The input contains four single-colour separator LINES forming a rectangle:
  two full-height vertical columns and two full-width horizontal rows (each line
  is the only one of its colour, the four border colours are always distinct).
  Inside the rectangle a scattered MARKER colour appears -- the marker colour is
  always the globally most-common non-background colour, and it equals exactly
  one of the four border colours.  The marker "falls" (gravity) toward the
  border whose colour matches it: if the marker colour == bottom border colour
  the markers fill each interior column downward from the topmost marker to the
  bottom; == top -> fill upward; == right -> fill each interior row rightward
  from the leftmost marker; == left -> fill leftward.

  Output = the rectangle (the two separator rows/cols and everything between
  them), cropped to the top-left, with the four border lines copied verbatim
  from the input and the strict interior replaced by the gravity-filled marker
  (filled cells -> marker colour, the rest -> background 0).

Graph (opset 12).  All derived from the one-hot input by a fixed op sequence,
no per-example constants:

  present  = ReduceSum(input[:,1:])>0                     occupied (non-bg) cells
  colfill  = sum_rows present ; rowfill = sum_cols present
  csep     = colfill==max(colfill)   (the 2 separator columns; full height)
  rsep     = rowfill==max(rowfill)   (the 2 separator rows;   full width)
  ?box     = between first & last separator (cumsum & reverse-cumsum >=1)
  ?in      = box & !sep             (strict interior rows/cols)
  imask    = outer(rin,cin)         (strict interior cells)
  M        = ArgMax(channel histogram, ch0 zeroed)        marker colour index
  mint     = input[M] * imask                              interior markers only
  fdown/up = cumsum(mint, rows) (and reversed) > 0
  fright/left = cumsum(mint, cols) (and reversed) > 0
  Lc/Rc/Tc/Bc = colour of each border line (ArgMax over the line cells)
  fill     = sum of the four fills gated by (border colour == M); * imask
  out      = input*(1-imask)                                keep borders
             + onehot(M)*fill                               filled interior
             + onehot(0)*imask*(1-fill)                     unfilled interior -> bg
  Pr,Pc    = compaction matrices (rank of selected box rows/cols)
  output   = Pr @ out @ Pc^T  > 0   (reposition box to top-left; bool, FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task138.onnx"
TASK = 138
F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL


def build():
    init = [
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
        numpy_helper.from_array(np.array([0], np.int64), "zeroidx"),
        numpy_helper.from_array(np.array([1, 30, 30], np.int64), "shp1_30_30b"),
        # iota for rank-equality comparisons, fp16 (30,) and (30,1)
        numpy_helper.from_array(np.arange(30, dtype=np.float16), "iotaR"),
        numpy_helper.from_array(np.arange(30, dtype=np.float16).reshape(30, 1), "iotaC"),
        numpy_helper.from_array(np.array([30], np.int64), "shp30"),
        numpy_helper.from_array(np.array([30, 1], np.int64), "shp30x1"),
        numpy_helper.from_array(np.array([1, 30, 1], np.int64), "shp1_30_1"),
        numpy_helper.from_array(np.array([1, 1, 30], np.int64), "shp1_1_30"),
        # channel-0 mask to zero ch0 in histogram (ArgMax ignores ch0)
        numpy_helper.from_array(
            np.where(np.arange(10) == 0, 0.0, 1.0).astype(np.float32), "ch0mask"),
        # triangular ones matrices (fp16) used for cumsum-as-matmul:
        #   Ltri @ v = forward cumsum ; Utri @ v = reverse cumsum (over a 30-vec)
        #   for plane (.,30,30): Ltri @ plane = cumsum down rows;
        #   plane @ Ltri^T = cumsum right over cols.
        numpy_helper.from_array(np.tril(np.ones((30, 30), np.float16)), "Ltri"),
        numpy_helper.from_array(np.triu(np.ones((30, 30), np.float16)), "Utri"),
    ]

    nodes = [
        # ---- occupancy (exclude channel 0) --------------------------------
        # present = (sum over all channels) - channel0   (1,30,30)
        # pad cells are all-zero so present=0; real bg cells have ch0=1 so
        # present=0; only non-background real cells contribute.  (fp32 -> fp16)
        helper.make_node("ReduceSum", ["input"], ["allsum"], axes=[1], keepdims=0),  # (1,30,30)
        helper.make_node("Gather", ["input", "zeroidx"], ["ch0p"], axis=1),  # (1,1,30,30)
        helper.make_node("Reshape", ["ch0p", "shp1_30_30b"], ["ch0plane"]),  # (1,30,30)
        helper.make_node("Sub", ["allsum", "ch0plane"], ["present32"]),  # (1,30,30) f32
        helper.make_node("Cast", ["present32"], ["present"], to=F16),  # (1,30,30) f16
        # colfill (1,30) sum over rows(axis1); rowfill (1,30) sum over cols(axis2)
        helper.make_node("ReduceSum", ["present"], ["colfill2"], axes=[1], keepdims=0),  # (1,30)
        helper.make_node("ReduceSum", ["present"], ["rowfill2"], axes=[2], keepdims=0),  # (1,30)
        helper.make_node("Reshape", ["colfill2", "shp30"], ["colfill"]),  # (30,)
        helper.make_node("Reshape", ["rowfill2", "shp30"], ["rowfill"]),  # (30,)
        helper.make_node("ReduceMax", ["colfill"], ["cmax"], axes=[0], keepdims=1),
        helper.make_node("ReduceMax", ["rowfill"], ["rmax"], axes=[0], keepdims=1),
        helper.make_node("Equal", ["colfill", "cmax"], ["csepb"]),
        helper.make_node("Equal", ["rowfill", "rmax"], ["rsepb"]),
        helper.make_node("Cast", ["csepb"], ["csep"], to=F16),  # (30,)
        helper.make_node("Cast", ["rsepb"], ["rsep"], to=F16),  # (30,)
        # ---- box masks (between first and last separator, inclusive) ------
        # ccum = forward cumsum (Ltri@csep); ccrev = reverse cumsum (Utri@csep)
        helper.make_node("MatMul", ["Ltri", "csep"], ["ccum"]),
        helper.make_node("MatMul", ["Ltri", "rsep"], ["rcum"]),
        helper.make_node("MatMul", ["Utri", "csep"], ["ccrev"]),
        helper.make_node("MatMul", ["Utri", "rsep"], ["rcrev"]),
        helper.make_node("Greater", ["ccum", "zero"], ["cf"]),
        helper.make_node("Greater", ["ccrev", "zero"], ["cr"]),
        helper.make_node("And", ["cf", "cr"], ["cboxb"]),
        helper.make_node("Greater", ["rcum", "zero"], ["rf"]),
        helper.make_node("Greater", ["rcrev", "zero"], ["rr"]),
        helper.make_node("And", ["rf", "rr"], ["rboxb"]),
        helper.make_node("Cast", ["cboxb"], ["cbox"], to=F16),  # (30,)
        helper.make_node("Cast", ["rboxb"], ["rbox"], to=F16),  # (30,)
        # strict interior cols/rows = box & !sep
        helper.make_node("Sub", ["cbox", "csep"], ["cin"]),  # (30,)
        helper.make_node("Sub", ["rbox", "rsep"], ["rin"]),  # (30,)
        # imask (1,30,30) = outer(rin,cin)
        helper.make_node("Reshape", ["rin", "shp1_30_1"], ["rin3"]),  # (1,30,1)
        helper.make_node("Reshape", ["cin", "shp1_1_30"], ["cin3"]),  # (1,1,30)
        helper.make_node("Mul", ["rin3", "cin3"], ["imask"]),  # (1,30,30)
        # ---- marker colour index M ----------------------------------------
        helper.make_node("ReduceSum", ["input"], ["hist0"], axes=[0, 2, 3], keepdims=0),  # (10,) f32
        helper.make_node("Mul", ["hist0", "ch0mask"], ["hist"]),  # zero ch0 count
        helper.make_node("ArgMax", ["hist"], ["Midx"], axis=0, keepdims=1),  # (1,)
        helper.make_node("Gather", ["input", "Midx"], ["Mmap4"], axis=1),  # (1,1,30,30) f32
        helper.make_node("Reshape", ["Mmap4", "shp1_30_30"], ["Mmap32"]),  # (1,30,30) f32
        helper.make_node("Cast", ["Mmap32"], ["Mmap"], to=F16),  # (1,30,30) f16
        helper.make_node("Mul", ["Mmap", "imask"], ["mint"]),  # (1,30,30) interior markers
        # ---- border line colours (ArgMax over each line's cells) ----------
        # leftcol = csep & ccum==1 ; rightcol = csep & ccum==2
        helper.make_node("Equal", ["ccum", "one"], ["cc1b"]),
        helper.make_node("Equal", ["ccum", "two"], ["cc2b"]),
        helper.make_node("Equal", ["rcum", "one"], ["rc1b"]),
        helper.make_node("Equal", ["rcum", "two"], ["rc2b"]),
        helper.make_node("Cast", ["cc1b"], ["cc1"], to=F16),
        helper.make_node("Cast", ["cc2b"], ["cc2"], to=F16),
        helper.make_node("Cast", ["rc1b"], ["rc1"], to=F16),
        helper.make_node("Cast", ["rc2b"], ["rc2"], to=F16),
        helper.make_node("Mul", ["csep", "cc1"], ["leftcol"]),   # (30,)
        helper.make_node("Mul", ["csep", "cc2"], ["rightcol"]),  # (30,)
        helper.make_node("Mul", ["rsep", "rc1"], ["toprow"]),    # (30,)
        helper.make_node("Mul", ["rsep", "rc2"], ["botrow"]),    # (30,)
        # build 2D line masks (1,30,30) and the colour via ArgMax(sum over cells)
        helper.make_node("Reshape", ["leftcol", "shp1_1_30"], ["leftc3"]),
        helper.make_node("Reshape", ["rightcol", "shp1_1_30"], ["rightc3"]),
        helper.make_node("Reshape", ["toprow", "shp1_30_1"], ["topr3"]),
        helper.make_node("Reshape", ["botrow", "shp1_30_1"], ["botr3"]),
        helper.make_node("Reshape", ["rbox", "shp1_30_1"], ["rbox3"]),
        helper.make_node("Reshape", ["cbox", "shp1_1_30"], ["cbox3"]),
        # use STRICT interior rows/cols so separator crossings don't pollute
        # the per-line colour (ReduceMax over a pure single-colour segment).
        helper.make_node("Mul", ["rin3", "leftc3"], ["leftmask"]),   # (1,30,30)
        helper.make_node("Mul", ["rin3", "rightc3"], ["rightmask"]),
        helper.make_node("Mul", ["topr3", "cin3"], ["topmask"]),
        helper.make_node("Mul", ["botr3", "cin3"], ["botmask"]),
    ]

    init += [
        numpy_helper.from_array(np.array([1], np.int64), "c1"),
        numpy_helper.from_array(np.array([10], np.int64), "c10"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1s"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2s"),
        numpy_helper.from_array(np.array(2.0, np.float16), "two"),
        numpy_helper.from_array(np.array([1, 30, 30], np.int64), "shp1_30_30"),
        numpy_helper.from_array(np.array([1, 1, 30, 30], np.int64), "shp1_1_30_30"),
        numpy_helper.from_array(np.array([1, 1, 1], np.int64), "shp1_1_1"),
        # 1x1 conv weight [0,1,...,9] (out_ch=1,in_ch=10,1,1) -> colour id plane
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "colorW"),
    ]

    # ---- input colour-id plane (1,30,30): sum_ch ch * input[ch] -----------
    # done as a 1x1 Conv with weights [0,1,...,9] to avoid a (1,10,30,30) temp.
    nodes += [
        helper.make_node("Conv", ["input", "colorW"], ["inpcolor4"]),  # (1,1,30,30) f32
        helper.make_node("Reshape", ["inpcolor4", "shp1_30_30b"], ["inpcolor32"]),  # (1,30,30) f32
        helper.make_node("Cast", ["inpcolor32"], ["inpcolor"], to=F16),  # (1,30,30) f16
        # M colour value as float (1,1,1)
        helper.make_node("Cast", ["Midx"], ["Midxf"], to=F16),         # (1,)
        helper.make_node("Reshape", ["Midxf", "shp1_1_1"], ["Mval"]),  # (1,1,1)
    ]

    # ---- border line colours via ReduceMax(inpcolor * linemask) -----------
    # (each line is a single colour, so the max over its cells is that colour)
    for name, sel in [("botmask", "dDb"), ("topmask", "dUb"),
                      ("rightmask", "dRb"), ("leftmask", "dLb")]:
        nodes.append(helper.make_node("Mul", ["inpcolor", name], [name + "v"]))   # (1,30,30)
        nodes.append(helper.make_node("ReduceMax", [name + "v"], [name + "c"],
                                      axes=[0, 1, 2], keepdims=1))  # (1,1,1)
        # compare to M colour value (Midx cast to float, reshaped to (1,1,1))
        nodes.append(helper.make_node("Equal", [name + "c", "Mval"], [sel]))       # (1,1,1) bool

    nodes += [
        # direction selectors as scalar bool () for Where
        helper.make_node("Reshape", ["dDb", "shp11"], ["dDsc"]),  # ()
        helper.make_node("Reshape", ["dUb", "shp11"], ["dUsc"]),
        helper.make_node("Reshape", ["dRb", "shp11"], ["dRsc"]),
        helper.make_node("Reshape", ["dLb", "shp11"], ["dLsc"]),
        # rowMat = down?Ltri : up?Utri : eye   (eye covers left/right => no row cumsum)
        helper.make_node("Where", ["dUsc", "Utri", "eye30"], ["rmUE"]),   # (30,30)
        helper.make_node("Where", ["dDsc", "Ltri", "rmUE"], ["rowMat"]),  # (30,30)
        # colMat = right?LtriT : left?UtriT : eye
        helper.make_node("Where", ["dRsc", "LtriT", "eye30"], ["cmRE"]),  # (30,30)
        helper.make_node("Where", ["dLsc", "UtriT", "cmRE"], ["colMat"]),  # (30,30)
        helper.make_node("MatMul", ["rowMat", "mint"], ["frow"]),   # (1,30,30)
        helper.make_node("MatMul", ["frow", "colMat"], ["fcum"]),   # (1,30,30)
        helper.make_node("Greater", ["fcum", "zero"], ["fcb"]),     # (1,30,30) bool
        helper.make_node("Cast", ["fcb"], ["fcf"], to=F16),
        helper.make_node("Mul", ["fcf", "imask"], ["fill"]),  # (1,30,30)
    ]
    init += [
        numpy_helper.from_array(np.array([1, 1], np.int64), "shp11"),
        numpy_helper.from_array(np.eye(30, dtype=np.float16), "eye30"),
        numpy_helper.from_array(np.tril(np.ones((30, 30), np.float16)).T, "LtriT"),
        numpy_helper.from_array(np.triu(np.ones((30, 30), np.float16)).T, "UtriT"),
    ]

    # ---- colour plane (1,30,30) -------------------------------------------
    # colorplane = (inpcolor*(1-imask) + M*fill) * boxmask
    nodes += [
        helper.make_node("Sub", ["onef", "imask"], ["notimask"]),       # (1,30,30)
        helper.make_node("Mul", ["inpcolor", "notimask"], ["bordercol"]),  # (1,30,30)
        helper.make_node("Mul", ["fill", "Mval"], ["fillcol"]),         # (1,30,30) M*fill
        helper.make_node("Add", ["bordercol", "fillcol"], ["cp0"]),     # (1,30,30)
        # boxmask = outer(rbox, cbox)
        helper.make_node("Reshape", ["rbox", "shp1_30_1"], ["rbox3b"]),  # (1,30,1)
        helper.make_node("Reshape", ["cbox", "shp1_1_30"], ["cbox3b"]),  # (1,1,30)
        helper.make_node("Mul", ["rbox3b", "cbox3b"], ["boxmask"]),      # (1,30,30)
        helper.make_node("Mul", ["cp0", "boxmask"], ["colorplane"]),     # (1,30,30)
    ]
    init.append(numpy_helper.from_array(np.array(1.0, np.float16).reshape(1, 1, 1), "onef"))

    # ---- reposition colorplane and boxmask, then one-hot ------------------
    nodes += [
        helper.make_node("MatMul", ["Ltri", "rbox"], ["rcs0"]),
        helper.make_node("Sub", ["rcs0", "one"], ["rcs"]),
        helper.make_node("Mul", ["rbox", "rcs"], ["rrank0"]),
        helper.make_node("Sub", ["rbox", "one"], ["rboxm1"]),
        helper.make_node("Add", ["rrank0", "rboxm1"], ["rrank"]),
        helper.make_node("MatMul", ["Ltri", "cbox"], ["ccs0"]),
        helper.make_node("Sub", ["ccs0", "one"], ["ccs"]),
        helper.make_node("Mul", ["cbox", "ccs"], ["crank0"]),
        helper.make_node("Sub", ["cbox", "one"], ["cboxm1"]),
        helper.make_node("Add", ["crank0", "cboxm1"], ["crank"]),
        helper.make_node("Equal", ["iotaC", "rrank"], ["Prb"]),  # (30,30) [k,i]
        helper.make_node("Cast", ["Prb"], ["Pr"], to=F16),
        helper.make_node("Reshape", ["crank", "shp30x1"], ["crankc"]),
        helper.make_node("Equal", ["crankc", "iotaR"], ["PcTb"]),  # (30,30) [i,k]
        helper.make_node("Cast", ["PcTb"], ["PcT"], to=F16),
        helper.make_node("MatMul", ["Pr", "colorplane"], ["cpt"]),   # (1,30,30) f16
        helper.make_node("MatMul", ["cpt", "PcT"], ["cprep"]),       # (1,30,30) repositioned colour
        helper.make_node("MatMul", ["Pr", "boxmask"], ["bmt"]),
        helper.make_node("MatMul", ["bmt", "PcT"], ["bmrep"]),       # (1,30,30) repositioned valid
        # one-hot: output[ch] = (cprep==ch) & (bmrep>0)
        helper.make_node("Reshape", ["cprep", "shp1_1_30_30"], ["cprep4"]),  # (1,1,30,30)
        helper.make_node("Equal", ["cprep4", "iotaCh16"], ["eqch"]),  # (1,10,30,30) bool
        helper.make_node("Reshape", ["bmrep", "shp1_1_30_30"], ["bmrep4"]),  # (1,1,30,30)
        helper.make_node("Greater", ["bmrep4", "zero16"], ["validb"]),  # (1,1,30,30) bool
        helper.make_node("And", ["eqch", "validb"], ["output"]),  # (1,10,30,30) bool FREE
    ]
    init += [
        numpy_helper.from_array(np.array(0.0, np.float16), "zero16"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "iotaCh16"),
    ]

    graph = helper.make_graph(
        nodes, "t138_framecrop",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
