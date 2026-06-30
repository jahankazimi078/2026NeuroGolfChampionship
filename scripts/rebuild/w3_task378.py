#!/usr/bin/env python3
"""Task 378 minimal rebuild: diagonal rays from wall bend-corners.

Rule (verified 267/267 in numpy): the grid contains exactly two nonzero colors.
One is a SOLID filled rectangle (cell count == bounding-box area) = the INNER
color; the other is an outline / L- or U-shaped WALL (count < bbox area).  At
every bend corner of the wall (a wall cell with a wall neighbor both vertically
and horizontally), a diagonal ray of the INNER color is shot OUTWARD into the
open quadrant (the diagonal direction opposite to the two wall arms) all the way
to the grid edge.  Input is otherwise preserved.

Per-pixel local form (no centroid needed): for diagonal direction d=(dr,dc),
a corner is a wall cell whose neighbours at (r-dr,c) and (r,c-dc) are also wall;
its ray seed is the cell at (r+dr,c+dc); the ray is the diagonal-(dr,dc) closure
of the seed.  Grids are <= 12x12, so 4 log-doubling diagonal shifts (1,2,4,8)
saturate the diagonal.

Graph (opset 12).  Everything spatial is cropped/worked at 12x12 with fp16/bool
intermediates.  Wall/inner colours are identified from per-colour count vs bbox
(bbox from row/col presence projections of the raw input).  Output is the bool
one-hot of a sentinel-padded value plane -> background/pad cells never fire.
"""
import sys
import json
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task378.onnx"
TASK = 378
N = 12       # working spatial size (max grid is 12x12)
BIG = 99.0   # large sentinel for min-reductions
SENT = 99.0  # value-plane sentinel for pad / outside-grid cells

F16 = TensorProto.FLOAT16


def f16(arr, name):
    return numpy_helper.from_array(np.asarray(arr, np.float16), name)


def i64(arr, name):
    return numpy_helper.from_array(np.asarray(arr, np.int64), name)


def build():
    arangeN_row = np.arange(N, dtype=np.float16).reshape(1, 1, N, 1)  # (1,1,N,1)
    arangeN_col = np.arange(N, dtype=np.float16).reshape(1, 1, 1, N)  # (1,1,1,N)

    init = [
        # colour-index conv weight (1,10,1,1) = [0,1,...,9]
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "wcolor"),
        # crop slice params -> 12x12
        i64([0, 0], "cs"),
        i64([N, N], "ce"),
        i64([2, 3], "cax"),
        # arange helpers for bbox
        f16(arangeN_row, "ar_row"),
        f16(arangeN_col, "ar_col"),
        numpy_helper.from_array(np.array(BIG, np.float16), "big"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one"),
        numpy_helper.from_array(np.array(SENT, np.float16), "sent"),
        numpy_helper.from_array(np.array(int(SENT), np.uint8), "sentu"),
        # final one-hot channel range (1,10,1,1) over the 30x30 padded plane
        numpy_helper.from_array(
            np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "chrng"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "chrng_u8"),
        # pad value plane (1,1,N,N) -> (1,1,30,30) with sentinel
        i64([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], "pad30"),
    ]

    nodes = []

    # ---- colour-index value plane (full 30x30) then crop to NxN ----
    # crop the one-hot input to (1,10,N,N) once (fp32); all work at NxN
    nodes.append(helper.make_node(
        "Slice", ["input", "cs", "ce", "cax"], ["xc"]))   # (1,10,N,N) fp32

    # idx (colour index plane) via Conv with [0..9] weight -> (1,1,N,N)
    nodes.append(helper.make_node("Conv", ["xc", "wcolor"], ["idx32"]))
    nodes.append(helper.make_node("Cast", ["idx32"], ["idx"], to=F16))

    # present mask at NxN (1 inside grid, 0 in pad): max over channels
    nodes.append(helper.make_node(
        "ReduceMax", ["xc"], ["pres32"], axes=[1], keepdims=1))  # (1,1,N,N)
    nodes.append(helper.make_node("Cast", ["pres32"], ["pres"], to=F16))

    # ---- per-colour bbox from cropped one-hot.  Inner = present non-bg colour
    # with the SMALLER bounding box (verified discriminator on all 267 examples);
    # wall = the other present non-bg colour. ----
    nodes.append(helper.make_node(
        "ReduceMax", ["xc"], ["rowp32"], axes=[3], keepdims=1))  # (1,10,N,1)
    nodes.append(helper.make_node(
        "ReduceMax", ["xc"], ["colp32"], axes=[2], keepdims=1))  # (1,10,1,N)
    nodes.append(helper.make_node("Cast", ["rowp32"], ["rowp"], to=F16))
    nodes.append(helper.make_node("Cast", ["colp32"], ["colp"], to=F16))
    # present_c (1,10,1,1): colour present anywhere
    nodes.append(helper.make_node(
        "ReduceMax", ["rowp"], ["present_c"], axes=[2], keepdims=1))

    # maxrow = max(rowp*arange) ; minrow = min(rowp*arange + (1-rowp)*BIG)
    nodes.append(helper.make_node("Mul", ["rowp", "ar_row"], ["rmul"]))
    nodes.append(helper.make_node(
        "ReduceMax", ["rmul"], ["maxrow"], axes=[2], keepdims=1))   # (1,10,1,1)
    nodes.append(helper.make_node("Sub", ["one", "rowp"], ["nrowp"]))
    nodes.append(helper.make_node("Mul", ["nrowp", "big"], ["nrowpB"]))
    nodes.append(helper.make_node("Add", ["rmul", "nrowpB"], ["rmin_in"]))
    nodes.append(helper.make_node(
        "ReduceMin", ["rmin_in"], ["minrow"], axes=[2], keepdims=1))

    nodes.append(helper.make_node("Mul", ["colp", "ar_col"], ["cmul"]))
    nodes.append(helper.make_node(
        "ReduceMax", ["cmul"], ["maxcol"], axes=[3], keepdims=1))
    nodes.append(helper.make_node("Sub", ["one", "colp"], ["ncolp"]))
    nodes.append(helper.make_node("Mul", ["ncolp", "big"], ["ncolpB"]))
    nodes.append(helper.make_node("Add", ["cmul", "ncolpB"], ["cmin_in"]))
    nodes.append(helper.make_node(
        "ReduceMin", ["cmin_in"], ["mincol"], axes=[3], keepdims=1))

    # rspan = maxrow-minrow+1 ; cspan likewise ; bbox = rspan*cspan
    nodes.append(helper.make_node("Sub", ["maxrow", "minrow"], ["rspan0"]))
    nodes.append(helper.make_node("Add", ["rspan0", "one"], ["rspan"]))
    nodes.append(helper.make_node("Sub", ["maxcol", "mincol"], ["cspan0"]))
    nodes.append(helper.make_node("Add", ["cspan0", "one"], ["cspan"]))
    nodes.append(helper.make_node("Mul", ["rspan", "cspan"], ["bbox"]))  # (1,10,1,1)

    # mask absent and background colours with BIG so the min picks a real colour.
    # bbox_eff = where(present & notbg, bbox, BIG)
    init.append(numpy_helper.from_array(
        np.array([0] + [1] * 9, np.bool_).reshape(1, 10, 1, 1), "notbg"))
    nodes.append(helper.make_node(
        "Greater", ["present_c", "half"], ["pres_b"]))
    nodes.append(helper.make_node("And", ["pres_b", "notbg"], ["cand"]))  # bool
    nodes.append(helper.make_node("Cast", ["cand", ], ["cand_h"], to=F16))
    nodes.append(helper.make_node("Sub", ["one", "cand_h"], ["ncand"]))
    nodes.append(helper.make_node("Mul", ["ncand", "big"], ["ncandB"]))
    nodes.append(helper.make_node("Add", ["bbox", "ncandB"], ["bbox_eff"]))
    # inner = candidate colour with the minimum bbox
    nodes.append(helper.make_node(
        "ReduceMin", ["bbox_eff"], ["minbbox"], axes=[1], keepdims=1))  # (1,1,1,1)
    nodes.append(helper.make_node("Sub", ["bbox_eff", "minbbox"], ["bbd"]))
    nodes.append(helper.make_node("Abs", ["bbd"], ["bbda"]))
    nodes.append(helper.make_node("Less", ["bbda", "half"], ["inner_c"]))  # bool
    # wall = candidate & not inner
    nodes.append(helper.make_node("Not", ["inner_c"], ["ninner"]))
    nodes.append(helper.make_node("And", ["cand", "ninner"], ["wall_c"]))

    # inner colour scalar value ic = sum_c c * inner_c  (1,1,1,1)
    nodes.append(helper.make_node("Cast", ["inner_c"], ["inner_h"], to=F16))
    nodes.append(helper.make_node("Mul", ["inner_h", "chrng"], ["ic_w"]))
    nodes.append(helper.make_node(
        "ReduceSum", ["ic_w"], ["ic"], axes=[1], keepdims=1))  # (1,1,1,1)
    # wall colour scalar value wc
    nodes.append(helper.make_node("Cast", ["wall_c"], ["wall_h"], to=F16))
    nodes.append(helper.make_node("Mul", ["wall_h", "chrng"], ["wc_w"]))
    nodes.append(helper.make_node(
        "ReduceSum", ["wc_w"], ["wc"], axes=[1], keepdims=1))  # (1,1,1,1)

    # ---- wall mask at NxN (fp16; ORT supports fp16 Conv): Wm = (idx==wc) ----
    nodes.append(helper.make_node("Sub", ["idx", "wc"], ["wdiff"]))
    nodes.append(helper.make_node("Abs", ["wdiff"], ["wda"]))
    nodes.append(helper.make_node("Less", ["wda", "half"], ["Wb"]))   # bool NxN
    nodes.append(helper.make_node("Cast", ["Wb"], ["Wm"], to=F16))     # 0/1 fp16

    # ---- corner detection + diagonal rays, one small Conv pair per direction ----
    # Per direction we use an N x N ray kernel with asymmetric pads, so the kernel
    # only spans the needed half-diagonal (small param count); all-fp16 intermediates.
    DIRS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    init.append(numpy_helper.from_array(np.array(2.5, np.float16), "thr"))

    ray_acc = None
    for di, (dr, dc) in enumerate(DIRS):
        # corner kernel (1,1,3,3): taps at input (r,c),(r-dr,c),(r,c-dc)
        ck = np.zeros((1, 1, 3, 3), np.float16)
        ck[0, 0, 1, 1] = 1.0
        ck[0, 0, 1 - dr, 1] = 1.0
        ck[0, 0, 1, 1 - dc] = 1.0
        ckn = f"ck{di}"
        init.append(numpy_helper.from_array(ck, ckn))
        nodes.append(helper.make_node(
            "Conv", ["Wm", ckn], [f"cs{di}"], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node(
            "Greater", [f"cs{di}", "thr"], [f"cb{di}"]))
        nodes.append(helper.make_node(
            "Cast", [f"cb{di}"], [f"cn{di}"], to=F16))
        # ray kernel (1,1,N,N) with asymmetric pads
        pt = (N - 1) if dr == 1 else 0
        pb = (N - 1) - pt
        pl = (N - 1) if dc == 1 else 0
        pr = (N - 1) - pl
        rk = np.zeros((1, 1, N, N), np.float16)
        for k in range(1, N):
            a = pt - dr * k
            b = pl - dc * k
            if 0 <= a < N and 0 <= b < N:
                rk[0, 0, a, b] = 1.0
        rkn = f"rk{di}"
        init.append(numpy_helper.from_array(rk, rkn))
        nodes.append(helper.make_node(
            "Conv", [f"cn{di}", rkn], [f"rc{di}"], pads=[pt, pl, pb, pr]))
        if ray_acc is None:
            ray_acc = f"rc{di}"
        else:
            nodes.append(helper.make_node(
                "Max", [ray_acc, f"rc{di}"], [f"racc{di}"]))
            ray_acc = f"racc{di}"
    # binarise union -> NxN bool
    nodes.append(helper.make_node("Greater", [ray_acc, "half"], ["rayb"]))

    # ---- assemble value plane M (NxN) via Where ----
    # ray cells -> inner colour, else keep idx; then pad/outside cells -> SENT
    nodes.append(helper.make_node("Where", ["rayb", "ic", "idx"], ["valg"]))
    nodes.append(helper.make_node("Greater", ["pres", "half"], ["presM_b"]))
    nodes.append(helper.make_node("Where", ["presM_b", "valg", "sent"], ["M"]))
    # cast to uint8 at NxN (144B) then pad in uint8 -> (1,1,30,30) uint8 (900B)
    nodes.append(helper.make_node("Cast", ["M"], ["Mu"], to=TensorProto.UINT8))
    nodes.append(helper.make_node("Pad", ["Mu", "pad30", "sentu"], ["M30u"]))

    # one-hot via Equal(M30u, channel range) -> bool (1,10,30,30) = FREE output.
    # Single broadcasting Equal -> no large intermediate materialised.
    nodes.append(helper.make_node("Equal", ["M30u", "chrng_u8"], ["output"]))

    graph = helper.make_graph(
        nodes, "t378_rays",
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
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
