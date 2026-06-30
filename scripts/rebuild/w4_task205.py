#!/usr/bin/env python3
"""Task 205 minimal rebuild: cross-fill the noisy 2-color rectangle, repositioned to origin.

Rule (verified 266/266 in numpy): the input is uniform noise (colors 0-9) with one
solid axis-aligned rectangle of a dominant color D (6..10 per side) containing 1-3
"intruder" cells of a second color M.  The output (shape == block shape) draws, over
the block, color M in every block-row AND every block-column that contains an
intruder, else D (a union of crosses through the intruders).  The block is the
unique largest window of size hxw, h,w in 6..10, that is FULL (no padding) and whose
dominant color covers all but <=3 cells (the <=3 form a single second color M).

ONNX detection (integral image of the one-hot input, opset 12):
  cs   = CumSum(CumSum(oh,h),w) padded -> integral image (1,10,31,31)
  per (h,w): S = box-sums (1,10,30-h+1,30-w+1) via 4 slices;
             tot = ReduceSum_ch(S); mx = ReduceMax_ch(S);
             valid = (tot==h*w) & (mx>=tot-3) & (mx<tot);  area = h*w (constant)
             keep running global bestArea (Max) and the winner corner one-hot.
  winner corner -> dilate to hxw region -> block mask B (1,1,30,30).
  D = argmax color count in B; M = argmax color count in B excluding D.
  reposition B's block rows/cols to the origin via cumsum-rank selection matrices.
  output label L in {D, M, 250}; output = Equal(L30, range10) (bool, FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task205.onnx"
TASK = 205
N = 30
SIZES = [(h, w) for h in range(6, 11) for w in range(6, 11)]


def build():
    rng = np.arange(N)
    init = [
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "z4"),
        numpy_helper.from_array(np.array(3.0, np.float32), "THREE"),
        numpy_helper.from_array(np.array(0.0, np.float32), "F0"),
        numpy_helper.from_array(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "rng10f"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng10u"),
        numpy_helper.from_array(np.array(250, np.uint8), "SENT"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 0, 0], np.int64), "nopad"),
        numpy_helper.from_array(rng.astype(np.float32).reshape(1, N), "colrowf"),  # (1,30)
        numpy_helper.from_array(rng.astype(np.float32).reshape(N, 1), "rowcolf"),  # (30,1)
    ]

    nodes = []
    # one-hot already = input (1,10,30,30) float32.  Build integral image (float32; CumSum needs f32).
    nodes.append(helper.make_node("Cast", ["input"], ["ohf"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("CumSum", ["input", "ax2"], ["c1"]))
    nodes.append(helper.make_node("CumSum", ["c1", "ax3"], ["c2"]))
    init.append(numpy_helper.from_array(np.array(2, np.int64), "ax2"))
    init.append(numpy_helper.from_array(np.array(3, np.int64), "ax3"))
    # pad integral image with a leading zero row/col on H and W: cs (1,10,31,31)
    init.append(numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 0, 0], np.int64), "ipad"))
    nodes.append(helper.make_node("Pad", ["c2", "ipad", "F0"], ["cs"]))

    # running global best area (scalar broadcastable) and accumulated corner-region B.
    # We accumulate B = OR over sizes of (region dilated from winner-corner at that size).
    # winner-corner at a size = cells where validArea_size == bestArea (global).  Compute bestArea
    # first by a full pass, then a second pass to build B.  We do it in two passes over SIZES.

    # ---- pass 1: bestArea (1,1,30,30 fp16) ----
    cur = "negone"
    init.append(numpy_helper.from_array(np.full((1, 1, N, N), -1.0, np.float32), "negone"))
    for si, (h, w) in enumerate(SIZES):
        tag = f"a{si}"
        nr, nc = N - h + 1, N - w + 1
        # S = cs[:, :, h:, w:] - cs[:, :, :nr, w:] - cs[:, :, h:, :nc] + cs[:, :, :nr, :nc]
        starts_a = np.array([0, 0, h, w], np.int64)
        ends_a = np.array([1, 10, 31, 31], np.int64)
        starts_b = np.array([0, 0, 0, w], np.int64)
        ends_b = np.array([1, 10, nr, 31], np.int64)
        starts_c = np.array([0, 0, h, 0], np.int64)
        ends_c = np.array([1, 10, 31, nc], np.int64)
        starts_d = np.array([0, 0, 0, 0], np.int64)
        ends_d = np.array([1, 10, nr, nc], np.int64)
        for nm, s, e in [("sa", starts_a, ends_a), ("sb", starts_b, ends_b),
                         ("sc", starts_c, ends_c), ("sd", starts_d, ends_d)]:
            init.append(numpy_helper.from_array(s, f"{tag}_{nm}_s"))
            init.append(numpy_helper.from_array(e, f"{tag}_{nm}_e"))
            nodes.append(helper.make_node("Slice", ["cs", f"{tag}_{nm}_s", f"{tag}_{nm}_e"], [f"{tag}_{nm}"]))
        nodes.append(helper.make_node("Sub", [f"{tag}_sa", f"{tag}_sb"], [f"{tag}_t1"]))
        nodes.append(helper.make_node("Sub", [f"{tag}_t1", f"{tag}_sc"], [f"{tag}_t2"]))
        nodes.append(helper.make_node("Add", [f"{tag}_t2", f"{tag}_sd"], [f"{tag}_S"]))  # (1,10,nr,nc)
        nodes.append(helper.make_node("ReduceSum", [f"{tag}_S"], [f"{tag}_tot"], axes=[1], keepdims=1))
        nodes.append(helper.make_node("ReduceMax", [f"{tag}_S"], [f"{tag}_mx"], axes=[1], keepdims=1))
        # valid = (tot==area) & (mx>=tot-3) & (mx<tot)
        init.append(numpy_helper.from_array(np.array(float(h * w), np.float32), f"{tag}_area"))
        nodes.append(helper.make_node("Equal", [f"{tag}_tot", f"{tag}_area"], [f"{tag}_full"]))
        nodes.append(helper.make_node("Sub", [f"{tag}_tot", "THREE"], [f"{tag}_t3"]))
        nodes.append(helper.make_node("GreaterOrEqual", [f"{tag}_mx", f"{tag}_t3"], [f"{tag}_dom"]))
        nodes.append(helper.make_node("Less", [f"{tag}_mx", f"{tag}_tot"], [f"{tag}_hasi"]))
        nodes.append(helper.make_node("And", [f"{tag}_full", f"{tag}_dom"], [f"{tag}_v1"]))
        nodes.append(helper.make_node("And", [f"{tag}_v1", f"{tag}_hasi"], [f"{tag}_valid"]))
        # validArea (1,1,nr,nc): area where valid else -1
        nodes.append(helper.make_node("Where", [f"{tag}_valid", f"{tag}_area", "negone_s"], [f"{tag}_va_s"]))
        # pad to (1,1,30,30) with -1
        padarr = np.array([0, 0, 0, 0, 0, 0, h - 1, w - 1], np.int64)
        init.append(numpy_helper.from_array(padarr, f"{tag}_pad"))
        nodes.append(helper.make_node("Pad", [f"{tag}_va_s", f"{tag}_pad", "negone_sc"], [f"{tag}_va"]))
        nodes.append(helper.make_node("Max", [cur, f"{tag}_va"], [f"best{si}"]))
        cur = f"best{si}"
    init.append(numpy_helper.from_array(np.array(-1.0, np.float32), "negone_s"))   # scalar -1 (Where else)
    init.append(numpy_helper.from_array(np.array(-1.0, np.float32), "negone_sc"))  # pad const -1
    bestAreaMap = cur  # (1,1,30,30) max valid area per corner; global max is the winner's area
    nodes.append(helper.make_node("ReduceMax", [bestAreaMap], ["bestA"], keepdims=1))  # (1,1,1,1)

    # ---- pass 2: build block mask B by dilating winner corner of the winning size ----
    cur = "Bzero"
    init.append(numpy_helper.from_array(np.zeros((1, 1, N, N), np.float32), "Bzero"))
    for si, (h, w) in enumerate(SIZES):
        tag = f"a{si}"
        # winner corner at this size: validArea map (padded) == bestA AND equals area (only the winning size matches)
        # recompute the padded validArea reusing tag_va.
        nodes.append(helper.make_node("Equal", [f"{tag}_va", "bestA"], [f"{tag}_iswin0"]))
        # also require this size's area == bestA (avoid -1==-1 false positives already excluded; and
        # other sizes whose va==bestA only if their area==bestA, which then are valid windows of same area;
        # area is globally unique so safe).
        nodes.append(helper.make_node("Cast", [f"{tag}_iswin0"], [f"{tag}_winf"], to=TensorProto.FLOAT))
        # dilate corner (1,1,30,30) to hxw region via MaxPool with bottom-right reach:
        # region[r,c]=max over corner in [r-h+1..r, c-w+1..c]  -> MaxPool kernel (h,w) pads top-left (h-1,w-1)
        nodes.append(helper.make_node("MaxPool", [f"{tag}_winf"], [f"{tag}_reg"],
                                      kernel_shape=[h, w], pads=[h - 1, w - 1, 0, 0], strides=[1, 1]))
        nodes.append(helper.make_node("Max", [cur, f"{tag}_reg"], [f"B{si}"]))
        cur = f"B{si}"
    Bmap = cur  # (1,1,30,30) float16, 1.0 inside block region

    # D = argmax color count in B ; M = second.
    nodes.append(helper.make_node("Mul", ["ohf", Bmap], ["ohB"]))  # (1,10,30,30)
    nodes.append(helper.make_node("ReduceSum", ["ohB"], ["ccnt"], axes=[2, 3], keepdims=1))  # (1,10,1,1)
    nodes.append(helper.make_node("ReduceMax", ["ccnt"], ["cmax"], axes=[1], keepdims=1))  # (1,1,1,1)
    nodes.append(helper.make_node("Equal", ["ccnt", "cmax"], ["isD"]))  # one-hot color D (1,10,1,1)
    # D value = sum(rng10 * isD)  (only one true) ; but ties? D unique by max count.
    nodes.append(helper.make_node("Cast", ["isD"], ["isDf"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Mul", ["isDf", "rng10f"], ["Dprod"]))
    nodes.append(helper.make_node("ReduceSum", ["Dprod"], ["Dval"], axes=[1], keepdims=1))  # (1,1,1,1)
    # M: count excluding D -> set D's count to -1 then argmax
    nodes.append(helper.make_node("Where", ["isD", "negone_s", "ccnt"], ["cntNoD"]))
    nodes.append(helper.make_node("ReduceMax", ["cntNoD"], ["mmax"], axes=[1], keepdims=1))
    nodes.append(helper.make_node("Equal", ["cntNoD", "mmax"], ["isM"]))
    nodes.append(helper.make_node("Cast", ["isM"], ["isMf"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Mul", ["isMf", "rng10f"], ["Mprod"]))
    nodes.append(helper.make_node("ReduceSum", ["Mprod"], ["Mval"], axes=[1], keepdims=1))

    # intruder presence within block: ohM_in_block = oh channel M, masked by B.
    # build channel selector for M: ohB[:, M] -> use Mul by isMf then sum over channels.
    nodes.append(helper.make_node("Mul", ["ohB", "isMf"], ["ohMsel"]))  # zero except channel M
    nodes.append(helper.make_node("ReduceSum", ["ohMsel"], ["blkM"], axes=[1], keepdims=1))  # (1,1,30,30)
    # rowI[R] = 1 if any M in block row R ; colI[C] similarly
    nodes.append(helper.make_node("ReduceSum", ["blkM"], ["rowI4"], axes=[3], keepdims=1))  # (1,1,30,1)
    nodes.append(helper.make_node("ReduceSum", ["blkM"], ["colI4"], axes=[2], keepdims=1))  # (1,1,1,30)
    nodes.append(helper.make_node("Greater", ["rowI4", "F0"], ["rowIb"]))
    nodes.append(helper.make_node("Greater", ["colI4", "F0"], ["colIb"]))
    nodes.append(helper.make_node("Cast", ["rowIb"], ["rowIf"], to=TensorProto.FLOAT))  # (1,1,30,1)
    nodes.append(helper.make_node("Cast", ["colIb"], ["colIf"], to=TensorProto.FLOAT))  # (1,1,1,30)

    # block-row/col occupancy from B
    nodes.append(helper.make_node("ReduceSum", [Bmap], ["rowHas4"], axes=[3], keepdims=1))  # (1,1,30,1)
    nodes.append(helper.make_node("ReduceSum", [Bmap], ["colHas4"], axes=[2], keepdims=1))  # (1,1,1,30)
    nodes.append(helper.make_node("Greater", ["rowHas4", "F0"], ["rowHasB"]))
    nodes.append(helper.make_node("Greater", ["colHas4", "F0"], ["colHasB"]))
    nodes.append(helper.make_node("Cast", ["rowHasB"], ["rowHasf"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Cast", ["colHasB"], ["colHasf"], to=TensorProto.FLOAT))

    # ranks (cumsum of occupancy) -1 => destination index for each block row/col
    nodes.append(helper.make_node("CumSum", ["rowHasf", "ax2"], ["rrankc"]))  # (1,1,30,1)
    nodes.append(helper.make_node("CumSum", ["colHasf", "ax3"], ["crankc"]))  # (1,1,1,30)
    # subtract 1
    init.append(numpy_helper.from_array(np.array(1.0, np.float32), "ONE"))
    nodes.append(helper.make_node("Sub", ["rrankc", "ONE"], ["rrank"]))  # rank for block rows; non-block rows have rank of previous
    nodes.append(helper.make_node("Sub", ["crankc", "ONE"], ["crank"]))

    # selection: Sr[or,R]=1 iff rowHas[R] and rrank[R]==or.  Build via broadcast equality.
    # rrank shape (1,1,30,1) over R on axis2.  'or' index vector over axis... we want output rows 'or'.
    # Make rrank as (30,) vector over R, compare to or-vector (30,).
    nodes.append(helper.make_node("Reshape", ["rrank", "shp30"], ["rrankv"]))  # (30,)
    nodes.append(helper.make_node("Reshape", ["crank", "shp30"], ["crankv"]))
    nodes.append(helper.make_node("Reshape", ["rowHasf", "shp30"], ["rowHasv"]))
    nodes.append(helper.make_node("Reshape", ["colHasf", "shp30"], ["colHasv"]))
    nodes.append(helper.make_node("Reshape", ["rowIf", "shp30"], ["rowIv"]))
    nodes.append(helper.make_node("Reshape", ["colIf", "shp30"], ["colIv"]))
    init.append(numpy_helper.from_array(np.array([N], np.int64), "shp30"))

    # Sr (or x R): or on rows (rowcolf (30,1)), R on cols (colrowf (1,30)); equal rrankv broadcast & rowHas
    # rrankv as (1,30) over R ; or as (30,1)
    nodes.append(helper.make_node("Reshape", ["rrankv", "shp1_30"], ["rrank1R"]))  # (1,30)
    nodes.append(helper.make_node("Reshape", ["rowHasv", "shp1_30"], ["rowHas1R"]))
    nodes.append(helper.make_node("Reshape", ["crankv", "shp1_30"], ["crank1C"]))
    nodes.append(helper.make_node("Reshape", ["colHasv", "shp1_30"], ["colHas1C"]))
    init.append(numpy_helper.from_array(np.array([1, N], np.int64), "shp1_30"))
    # or-vector as (30,1)
    nodes.append(helper.make_node("Equal", ["rrank1R", "rowcolf"], ["Sr_eq"]))   # (30,30) or x R
    nodes.append(helper.make_node("Cast", ["rowHas1R"], ["rowHasMaskR"], to=TensorProto.BOOL))
    nodes.append(helper.make_node("And", ["Sr_eq", "rowHasMaskR"], ["Sr_b"]))
    nodes.append(helper.make_node("Cast", ["Sr_b"], ["Sr"], to=TensorProto.FLOAT))  # (30,30)
    nodes.append(helper.make_node("Equal", ["crank1C", "rowcolf"], ["Sc_eq"]))   # (30,30) oc x C
    nodes.append(helper.make_node("Cast", ["colHas1C"], ["colHasMaskC"], to=TensorProto.BOOL))
    nodes.append(helper.make_node("And", ["Sc_eq", "colHasMaskC"], ["Sc_b"]))
    nodes.append(helper.make_node("Cast", ["Sc_b"], ["Sc"], to=TensorProto.FLOAT))  # (30,30)

    # placed markers: pr[or] = sum_R Sr[or,R]*rowI[R] ; pc[oc]=sum_C Sc[oc,C]*colI[C]
    init.append(numpy_helper.from_array(np.array([N, 1], np.int64), "shp30_1"))
    nodes.append(helper.make_node("Reshape", ["rowIv", "shp30_1"], ["rowIv_col"]))
    nodes.append(helper.make_node("Reshape", ["colIv", "shp30_1"], ["colIv_col"]))
    nodes.append(helper.make_node("MatMul", ["Sr", "rowIv_col"], ["pr_col"]))  # (30,1)
    nodes.append(helper.make_node("MatMul", ["Sc", "colIv_col"], ["pc_col"]))  # (30,1)
    # cross[or,oc] = (pr[or]+pc[oc])>0
    nodes.append(helper.make_node("Reshape", ["pr_col", "shp30_1"], ["pr_or"]))   # (30,1)
    nodes.append(helper.make_node("Reshape", ["pc_col", "shp1_30"], ["pc_oc"]))   # (1,30)
    nodes.append(helper.make_node("Add", ["pr_or", "pc_oc"], ["crosssum"]))       # (30,30)
    nodes.append(helper.make_node("Greater", ["crosssum", "F0"], ["cross"]))      # bool (30,30)

    # inblock at origin: or<h0 and oc<w0 where h0=#block rows, w0=#block cols
    nodes.append(helper.make_node("ReduceSum", ["rowHasv"], ["h0"], keepdims=1))  # (1,)
    nodes.append(helper.make_node("ReduceSum", ["colHasv"], ["w0"], keepdims=1))
    nodes.append(helper.make_node("Reshape", ["h0", "scal"], ["h0s"]))
    nodes.append(helper.make_node("Reshape", ["w0", "scal"], ["w0s"]))
    init.append(numpy_helper.from_array(np.array([1], np.int64), "scal"))
    nodes.append(helper.make_node("Less", ["rowcolf", "h0s"], ["inr"]))  # (30,1) or<h0
    nodes.append(helper.make_node("Less", ["colrowf", "w0s"], ["inc"]))  # (1,30) oc<w0
    nodes.append(helper.make_node("And", ["inr", "inc"], ["inblk"]))     # (30,30)

    # D,M scalars
    nodes.append(helper.make_node("Reshape", ["Dval", "scal"], ["Dsf"]))
    nodes.append(helper.make_node("Reshape", ["Mval", "scal"], ["Msf"]))
    nodes.append(helper.make_node("Cast", ["Dsf"], ["Du"], to=TensorProto.UINT8))
    nodes.append(helper.make_node("Cast", ["Msf"], ["Mu"], to=TensorProto.UINT8))
    # label (30,30): inblk ? (cross?M:D) : 250
    nodes.append(helper.make_node("Where", ["cross", "Mu", "Du"], ["lblin"]))    # (30,30) uint8
    nodes.append(helper.make_node("Where", ["inblk", "lblin", "SENT"], ["L"]))   # (30,30) uint8
    # reshape to (1,1,30,30) and Equal range10 -> (1,10,30,30) bool
    nodes.append(helper.make_node("Reshape", ["L", "shp1130"], ["L4"]))
    init.append(numpy_helper.from_array(np.array([1, 1, N, N], np.int64), "shp1130"))
    nodes.append(helper.make_node("Equal", ["L4", "rng10u"], ["output"]))

    graph = helper.make_graph(
        nodes, "t205_cross",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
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
    pts = points if points is not None else float("nan")
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} points={pts}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
