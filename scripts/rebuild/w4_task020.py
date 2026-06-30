#!/usr/bin/env python3
"""Task 020 minimal rebuild: D4 (8-fold) symmetry completion of a 5x5 motif.

Rule (verified 266/266 in numpy): the input holds a single 5x5 motif whose
nonzero bounding box is centered at integer cell (hr,hc). The output is the full
D4-symmetric completion of that motif: out[r,c] = max over the 8 dihedral images
of (r,c) about (hr,hc) of the input color there. Input cells are never
overwritten; empty orbit positions are filled from any nonzero orbit member.
All grids are 10x10.

Lean graph (opset 12): roll the 30x30 color grid so the motif center (hr,hc)
lands on the fixed point (15,15), take the elementwise max over the 8 dihedral
images about (15,15) (row/col reflections via reversed Slice, the four diagonal
images via Transpose), then roll back. Reflection about 15 maps i -> 30-i, i.e.
flip (i->29-i) followed by a +1 roll. Roll is done with a Gather along each axis
using index (arange(30) - shift) mod 30. Finally mask to the top-left 10x10 and
Equal vs [0..9] to emit the (1,10,30,30) bool output (output tensor is FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task020.onnx"
TASK = 20
N = 30
G = 10


def build():
    init = []

    def K(arr, name):
        init.append(numpy_helper.from_array(arr, name))
        return name

    K(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "convw")
    K(np.arange(N, dtype=np.int64), "ar")           # 0..29
    K(np.array(15, np.int64), "c15")
    K(np.array(N, np.int64), "Nn")
    K(np.array([N, N], np.int64), "shpNN")
    K(np.array([1, 1, N, N], np.int64), "shp4")
    K(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng")
    # 10x10 grid mask (1 inside, 0 outside) -> sentinel -1 outside
    ar2 = np.arange(N)
    gm = ((ar2[:, None] < G) & (ar2[None, :] < G))
    K(gm.reshape(1, 1, N, N), "gmask")              # bool inside 10x10
    K(np.array(255, np.uint8), "sent")
    # reverse-slice params (flip axis): start=-1,end=-(N+1),step=-1
    K(np.array([-1], np.int64), "rs_s")
    K(np.array([-(N + 1)], np.int64), "rs_e")
    K(np.array([-1], np.int64), "rs_st")
    K(np.array([0], np.int64), "ax0")
    K(np.array([1], np.int64), "ax1")
    K(np.array([1], np.int64), "one64")

    nodes = []

    def nd(op, i, o, **kw):
        nodes.append(helper.make_node(op, i, o, **kw))

    # ---- color grid (30,30) int8 via 1x1 conv collapsing channels ----
    nd("Conv", ["input", "convw"], ["csum"])                    # (1,1,30,30) f32
    nd("Cast", ["csum"], ["csum8"], to=TensorProto.INT8)        # (1,1,30,30) int8
    nd("Reshape", ["csum8", "shpNN"], ["col2"])                 # (30,30) int8

    # ---- bbox center (hr,hc): presence from conv output, no (30,30) int ----
    nd("ReduceMax", ["csum"], ["rowmaxc"], axes=[1, 3], keepdims=0)  # (1,30) rows
    nd("ReduceMax", ["csum"], ["colmaxc"], axes=[1, 2], keepdims=0)  # (1,30) cols
    nd("Greater", ["rowmaxc", "zerof"], ["rowpb"])
    nd("Greater", ["colmaxc", "zerof"], ["colpb"])
    K(np.array(0.0, np.float32), "zerof")
    nd("Cast", ["rowpb"], ["rowpr2"], to=TensorProto.INT32)        # (1,30)
    nd("Cast", ["colpb"], ["colpr2"], to=TensorProto.INT32)
    nd("Reshape", ["rowpr2", "shp30"], ["rowpr"])                  # (30,)
    nd("Reshape", ["colpr2", "shp30"], ["colpr"])
    K(np.array([N], np.int64), "shp30")
    nd("ArgMax", ["rowpr"], ["rmin"], axis=0, keepdims=0)
    nd("ArgMax", ["colpr"], ["cmin"], axis=0, keepdims=0)
    nd("Slice", ["rowpr", "rs_s", "rs_e", "ax0", "rs_st"], ["rrev"])
    nd("Slice", ["colpr", "rs_s", "rs_e", "ax0", "rs_st"], ["crev"])
    nd("ArgMax", ["rrev"], ["rmaxr"], axis=0, keepdims=0)
    nd("ArgMax", ["crev"], ["cmaxr"], axis=0, keepdims=0)
    nd("Sub", ["Nm1", "rmaxr"], ["rmax"])
    nd("Sub", ["Nm1", "cmaxr"], ["cmax"])
    K(np.array(N - 1, np.int64), "Nm1")
    nd("Add", ["rmin", "rmax"], ["rsum"])
    nd("Add", ["cmin", "cmax"], ["csum2"])
    nd("Div", ["rsum", "two"], ["hr"])
    nd("Div", ["csum2", "two"], ["hc"])
    K(np.array(2, np.int64), "two")

    # ---- roll so (hr,hc) -> (15,15): shift sr=15-hr, sc=15-hc ----
    nd("Sub", ["c15", "hr"], ["sr"])
    nd("Sub", ["c15", "hc"], ["sc"])
    # roll index along axis: idx = (arange - shift) mod N ; gather picks src
    nd("Sub", ["ar", "sr"], ["ridx0"])
    nd("Mod", ["ridx0", "Nn"], ["ridx"])           # (30,)
    nd("Sub", ["ar", "sc"], ["cidx0"])
    nd("Mod", ["cidx0", "Nn"], ["cidx"])
    nd("Gather", ["col2", "ridx"], ["rg0"], axis=0)
    nd("Gather", ["rg0", "cidx"], ["gr"], axis=1)  # rolled grid (30,30)

    # ---- 8 dihedral images about (15,15) ----
    # reflection about row/col 15 in one Gather: out[i]=src[(30-i)%30]
    def refl_row(src, tag):
        nd("Gather", [src, "reflidx"], [f"rr_{tag}"], axis=0)
        return f"rr_{tag}"

    def refl_col(src, tag):
        nd("Gather", [src, "reflidx"], [f"cc_{tag}"], axis=1)
        return f"cc_{tag}"

    K(((N - np.arange(N)) % N).astype(np.int64), "reflidx")  # reflect about 15

    # identity + transpose base
    nd("Transpose", ["gr"], ["grt"], perm=[1, 0])

    imgs = ["gr", "grt"]
    for base, tg in [("gr", "a"), ("grt", "b")]:
        r = refl_row(base, tg)
        c = refl_col(base, tg)
        rc = refl_col(r, tg + "rc")
        imgs += [r, c, rc]

    nd("Max", imgs, ["mx"])   # (30,30) int64

    # ---- roll back: shift by -sr,-sc -> idx=(arange+sr)modN ----
    nd("Add", ["ar", "sr"], ["bidx0"])
    nd("Mod", ["bidx0", "Nn"], ["bridx"])
    nd("Add", ["ar", "sc"], ["bcidx0"])
    nd("Mod", ["bcidx0", "Nn"], ["bcidx"])
    nd("Gather", ["mx", "bridx"], ["ub0"], axis=0)
    nd("Gather", ["ub0", "bcidx"], ["outc"], axis=1)   # (30,30)

    # ---- mask to 10x10 via Where(sentinel 255) and emit one-hot ----
    nd("Cast", ["outc"], ["outcu"], to=TensorProto.UINT8)   # colors 0..9
    nd("Reshape", ["outcu", "shp4"], ["outc4"])             # (1,1,30,30)
    nd("Where", ["gmask", "outc4", "sent"], ["outu"])       # 255 outside
    nd("Equal", ["outu", "rng"], ["output"])

    graph = helper.make_graph(
        nodes, "t020_d4sym",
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
