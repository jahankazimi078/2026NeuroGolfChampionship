#!/usr/bin/env python3
"""Task 216 minimal rebuild: pick the rectangle with the MOST 2s, move to origin.

Rule (verified 266/266 in numpy): inputs are 20x20. They contain several solid
axis-aligned rectangles of color 1 (each holding some color-2 cells), separated
by background with Chebyshev gap >= 2 (8-connectivity is clean, never merges two
rects; max rect dimension <= 18 inside the 20x20 frame). The output is the
rectangle that contains the maximum number of color-2 cells, copied to the
top-left corner of the grid (harness compares vs the expected one-hot at (0,0)).

Pipeline (opset 16). All connected-component work is done on the 20x20 active
region (input is padded to 30x30 but content lives in [0:20,0:20]); fp16 fields
to keep memory small:
  B    = nonzero mask (sum channels 1..9)                       (20,20) f16
  T2   = channel 2 (the 2-cells)                                (20,20) f32
  id0  = (r*20+c)*B    (background = 0; real ids 0..399)         (20,20) f16
  18x masked 3x3 MAX-propagation (8-conn):  f = MaxPool(f)*B
       -> label[cell] = MAX id in its rect = its bottom-right id (unique/rect)
  scatter-add T2 by label -> cnt[label]   ; gather back -> C    (per-cell count)
  Wm   = (C == ReduceMax(C)) & B           winner-rect mask     (20,20)
  reposition Wm-content to origin via separable cumsum shift matrices on 20-wide
       axes, producing channels 1,2 at the top-left, padded to (1,10,30,30).
"""
import sys, os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task216.onnx"
TASK = 216
M = 20          # active region
ITERS = 17      # >= max(h,w)-1 over all rects (max dim 18 in a 20x20 frame)
F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT
I64 = TensorProto.INT64


def build():
    rr, cc = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
    idgrid = (rr * M + cc + 1).astype(np.float16)  # (20,20), ids 1..400 (0 reserved for bg)

    init = [
        numpy_helper.from_array(np.array([1], np.int64), "one1"),
        numpy_helper.from_array(np.array([3], np.int64), "thr1"),
        numpy_helper.from_array(np.array([2], np.int64), "two1"),
        numpy_helper.from_array(np.array([10], np.int64), "ten1"),
        numpy_helper.from_array(np.array([0], np.int64), "zero1"),
        numpy_helper.from_array(np.array([M], np.int64), "M1"),
        numpy_helper.from_array(np.array([1], np.int64), "axc"),   # channel axis
        numpy_helper.from_array(np.array([2], np.int64), "axh"),   # height axis
        numpy_helper.from_array(np.array([3], np.int64), "axw"),   # width axis
        numpy_helper.from_array(idgrid.reshape(1, 1, M, M), "idgrid"),
        numpy_helper.from_array(np.array(0, np.int64), "ax0scalar"),
        numpy_helper.from_array(np.zeros(M * M + 1, np.float32), "cntbase"),
        numpy_helper.from_array(np.array([M * M], np.int64), "shpMM"),
        numpy_helper.from_array(np.array([M, M], np.int64), "shpM"),
        numpy_helper.from_array(np.array([1, M], np.int64), "shp1M"),
        numpy_helper.from_array(np.arange(M, dtype=np.float32).reshape(M, 1), "kcol"),
        numpy_helper.from_array(np.array(1.0, np.float32), "onef"),
        numpy_helper.from_array(np.array(0.25, np.float32), "qtr"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(np.array([1, 0, 0, 7, 0, 0], np.int64), "padch"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 30 - M, 30 - M], np.int64), "pad2d"),
    ]
    n = []

    # multi-axis slices (channel + h + w in one node each)
    init.append(numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axchw"))
    init.append(numpy_helper.from_array(np.array([0, 0, 0], np.int64), "st0"))
    init.append(numpy_helper.from_array(np.array([1, M, M], np.int64), "en1MM"))
    init.append(numpy_helper.from_array(np.array([2, 0, 0], np.int64), "st2"))
    init.append(numpy_helper.from_array(np.array([3, M, M], np.int64), "en3MM"))
    init.append(numpy_helper.from_array(np.array([1, 0, 0], np.int64), "st1"))
    # B (1,1,20,20): nonzero mask = 1 - channel0 in active region
    n.append(helper.make_node("Slice", ["input", "st0", "en1MM", "axchw"], ["ch0"]))  # (1,1,20,20)
    n.append(helper.make_node("Cast", ["ch0"], ["ch0_16"], to=F16))
    n.append(helper.make_node("Sub", ["one16", "ch0_16"], ["Bf16"]))               # (1,1,20,20) f16
    init.append(numpy_helper.from_array(np.array(1.0, np.float16), "one16"))
    # T2 (1,1,20,20): channel 2 in active region, f16
    n.append(helper.make_node("Slice", ["input", "st2", "en3MM", "axchw"], ["T2f32"]))   # (1,1,20,20)
    n.append(helper.make_node("Cast", ["T2f32"], ["T2"], to=F16))

    # id field f = idgrid * B  (background 0)
    n.append(helper.make_node("Mul", ["idgrid", "Bf16"], ["f0"]))
    cur = "f0"
    for it in range(ITERS):
        mp = f"mp{it}"; fn = f"f{it+1}"
        n.append(helper.make_node("MaxPool", [cur], [mp], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        n.append(helper.make_node("Mul", [mp, "Bf16"], [fn]))  # re-mask background to 0
        cur = fn
    # label = cur (1,1,20,20) f16, unique per rect (bottom-right id), 0 on background

    n.append(helper.make_node("Reshape", [cur, "shpMM"], ["lab_flat16"]))       # (400,) f16
    n.append(helper.make_node("Cast", ["lab_flat16"], ["lab_flat"], to=I64))    # (400,)
    n.append(helper.make_node("Reshape", ["T2f32", "shpMM"], ["t2_flat"]))      # (400,) f32
    n.append(helper.make_node("ScatterElements", ["cntbase", "lab_flat", "t2_flat"],
                              ["cnt"], axis=0, reduction="add"))                # (401,) f32
    n.append(helper.make_node("Gather", ["cnt", "lab_flat"], ["C_flat"], axis=0))  # (400,) f32
    n.append(helper.make_node("Reshape", ["C_flat", "shpM"], ["Cf"]))           # (20,20) f32
    n.append(helper.make_node("Cast", ["Cf"], ["C"], to=F16))                   # (20,20) f16
    n.append(helper.make_node("ReduceMax", ["C"], ["Cmax"], axes=[0, 1], keepdims=1))
    n.append(helper.make_node("Equal", ["C", "Cmax"], ["eqmax"]))
    n.append(helper.make_node("Cast", ["eqmax"], ["eqmaxf"], to=F16))
    # mask background: winner = (C==max) AND (C>0); C>0 only on nonzero rect cells
    n.append(helper.make_node("Greater", ["C", "zero16"], ["posC"]))            # (20,20) bool
    n.append(helper.make_node("Cast", ["posC"], ["posCf"], to=F16))
    n.append(helper.make_node("Mul", ["eqmaxf", "posCf"], ["Wm"]))              # (20,20) f16 winner mask

    # reposition to origin (20-wide separable shift)
    n.append(helper.make_node("ReduceMax", ["Wm"], ["rowsel"], axes=[1], keepdims=0))  # (20,) f16
    n.append(helper.make_node("ReduceMax", ["Wm"], ["colsel"], axes=[0], keepdims=0))  # (20,) f16
    n.append(helper.make_node("CumSum", ["rowsel", "ax0scalar"], ["rcum"]))
    n.append(helper.make_node("CumSum", ["colsel", "ax0scalar"], ["ccum"]))
    n.append(helper.make_node("Sub", ["rcum", "one16"], ["ridx"]))   # (20,) f16
    n.append(helper.make_node("Sub", ["ccum", "one16"], ["cidx"]))
    n.append(helper.make_node("Reshape", ["ridx", "shp1M"], ["ridx1"]))  # (1,20) f16
    n.append(helper.make_node("Reshape", ["cidx", "shp1M"], ["cidx1"]))
    n.append(helper.make_node("Sub", ["ridx1", "kcol16"], ["rdiff"]))  # (20,20) f16
    n.append(helper.make_node("Sub", ["cidx1", "kcol16"], ["cdiff"]))
    init.append(numpy_helper.from_array(np.arange(M, dtype=np.float16).reshape(M, 1), "kcol16"))
    n.append(helper.make_node("Mul", ["rdiff", "rdiff"], ["rd2"]))
    n.append(helper.make_node("Mul", ["cdiff", "cdiff"], ["cd2"]))
    n.append(helper.make_node("Less", ["rd2", "qtr16"], ["rhit"]))
    n.append(helper.make_node("Less", ["cd2", "qtr16"], ["chit"]))
    init.append(numpy_helper.from_array(np.array(0.25, np.float16), "qtr16"))
    n.append(helper.make_node("Cast", ["rhit"], ["rhitf"], to=F16))
    n.append(helper.make_node("Cast", ["chit"], ["chitf"], to=F16))
    n.append(helper.make_node("Reshape", ["rowsel", "shp1M"], ["rowsel1"]))  # f16
    n.append(helper.make_node("Reshape", ["colsel", "shp1M"], ["colsel1"]))  # f16
    n.append(helper.make_node("Mul", ["rhitf", "rowsel1"], ["Sr"]))  # (1,20) bcast -> (20,20) [k,j] f16
    n.append(helper.make_node("Mul", ["chitf", "colsel1"], ["Sc"]))  # f16

    # data: channels 1,2 derived from B and T2 (ch1 = B - T2, ch2 = T2), masked by Wm
    n.append(helper.make_node("Sub", ["Bf16", "T2"], ["ch1"]))  # (1,1,20,20) f16
    n.append(helper.make_node("Concat", ["ch1", "T2"], ["ch12_4"], axis=1))  # (1,2,20,20) f16
    n.append(helper.make_node("Reshape", ["ch12_4", "shp2MM"], ["ch12"]))  # (2,20,20) f16
    init.append(numpy_helper.from_array(np.array([2, M, M], np.int64), "shp2MM"))
    n.append(helper.make_node("Reshape", ["Wm", "shp11M"], ["Wm1"]))  # (1,20,20) f16
    init.append(numpy_helper.from_array(np.array([1, M, M], np.int64), "shp11M"))
    n.append(helper.make_node("Mul", ["ch12", "Wm1"], ["data"]))  # (2,20,20) f16

    n.append(helper.make_node("Reshape", ["Sr", "shp11M"], ["Sr1"]))  # (1,20,20) f16
    n.append(helper.make_node("MatMul", ["Sr1", "data"], ["tmp1"]))   # (2,20,20) f16
    n.append(helper.make_node("Transpose", ["Sc"], ["ScT"], perm=[1, 0]))  # (20,20)[j,k] f16
    n.append(helper.make_node("Reshape", ["ScT", "shp11M"], ["ScT1"]))  # (1,20,20) f16
    n.append(helper.make_node("MatMul", ["tmp1", "ScT1"], ["placed"]))  # (2,20,20) f16

    # threshold placed -> uint8, reshape to (1,2,20,20), single Pad -> output (free)
    n.append(helper.make_node("Greater", ["placed", "zero16"], ["placedb"]))     # (2,20,20) bool
    init.append(numpy_helper.from_array(np.array(0.0, np.float16), "zero16"))
    n.append(helper.make_node("Cast", ["placedb"], ["placedu"], to=TensorProto.UINT8))  # (2,20,20)
    n.append(helper.make_node("Reshape", ["placedu", "shp122"], ["placedu4"]))  # (1,2,20,20)
    init.append(numpy_helper.from_array(np.array([1, 2, M, M], np.int64), "shp122"))
    # Pad (1,2,20,20)->(1,10,30,30): before [0,1,0,0], after [0,7,10,10]
    n.append(helper.make_node("Pad", ["placedu4", "padall", "zerou"], ["output"]))
    init.append(numpy_helper.from_array(np.array([0, 1, 0, 0, 0, 7, 30 - M, 30 - M], np.int64), "padall"))
    init.append(numpy_helper.from_array(np.array(0, np.uint8), "zerou"))

    graph = helper.make_graph(
        n, "t216_max2_rect",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    onnx.save(build(), OUT)
    print("saved", OUT)
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} points={points}")


if __name__ == "__main__":
    main()
