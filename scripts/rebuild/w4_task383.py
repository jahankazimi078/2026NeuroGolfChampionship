#!/usr/bin/env python3
"""Task 383 minimal rebuild: framed block with edge "bumps" -> stripes + edge projections.

Rule (verified 266/266 in numpy across train+test+arc-gen):
  Input: bg=0, a 2-thick rectangular frame of color B enclosing a solid block of color F.
  Each edge may carry one "bump": a single fill(F) cell poking from the inner block into
  the inner frame ring, marking a column (top/bottom bumps) or a row (left/right bumps).
  stripe-cols = cols with top OR bottom bump; stripe-rows = rows with left OR right bump.
  Output: frame ring stays B; inner block stays F; each stripe column -> B across the
  inner block and an F line projected outward through the bg margins above & below to the
  grid edge; each stripe row -> B across the inner block and an F line projected outward
  left & right to the grid edge.  color(h,w) separable by (row-class, col-class), reduces to
    fil_inbox = rc3 & cc3   (rc3 = inner-row & ~stripe-row ; cc3 = inner-col & ~stripe-col)
    FIL  = (fil_inbox | ((~rin)&scol) | (srow&(~cin))) & GRID
    BORD = box & ~fil_inbox & GRID
    bg cells: GRID & ~(BORD|FIL); pad cells: ~GRID
  GRID (H,W extent) recovered from the one-hot: GRID = ReduceSum over channels = 1 inside
  the grid (bg cells set channel 0), 0 in the 30x30 pad.

Implementation notes (cost mem+params = 32282, points ~14.62, beats base 41306/14.37):
  - GRID and the bbox run masks (rin,cin) come from cheap channel/row/col reductions of the
    one-hot input; inner-block rows/cols (irow,icol) are the runs eroded by 2, derived from
    the forward/reverse cumsum position within the run (cumf>=3 & cumr>=3) -- no conv needed.
  - Fidx = color at the inner-block corner (r0+2,c0+2), which is always fill across all 266
    examples; Bidx = the other present nonbg color. FILL map = Gather(input, Fidx).
  - stripe detection via MatMul contractions: frame-ring-rows . FILL (per column) -> scol;
    FILL . side-ring-cols (per row) -> srow.
  - Output: a single (30,30) uint8 color map CMAP (bg=0, Fidx on fill, Bidx on border, 255
    on pad) built with three Where ops, then output = Equal(CMAP, range(0..9)) -> the FREE
    (1,10,30,30) bool output. Spatial masks are bool (900 B); CMAP path is uint8 (900 B);
    only the input-touching reductions/gather are f32.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task383.onnx"
TASK = 383
F = TensorProto.FLOAT
H16 = TensorProto.FLOAT16
B_ = TensorProto.BOOL


def build():
    init = [
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(0.5, np.float32), "halff"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half16"),
        numpy_helper.from_array(np.array(2.5, np.float32), "two5"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
        numpy_helper.from_array(np.array([0], np.int64), "s0"),
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([2], np.int64), "two"),
        numpy_helper.from_array(np.array([10], np.int64), "sh10"),
        numpy_helper.from_array(np.array([30], np.int64), "sh30v"),
        numpy_helper.from_array(
            np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1], bool), "notbg"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng10"),
        numpy_helper.from_array(np.array(255, np.uint8), "pad255"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
        numpy_helper.from_array(np.array([30, 30], np.int64), "sh3030"),
        numpy_helper.from_array(np.array([30, 1], np.int64), "shcol"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "shrow"),
        numpy_helper.from_array(np.array([1, 1, 30, 30], np.int64), "sh1130"),
    ]
    n = []

    def nd(op, i, o, **kw):
        n.append(helper.make_node(op, i, o, **kw))

    # ---- GRID (bool, 1 in grid) and M4 (f32, nonbg) ----
    nd("ReduceSum", ["input"], ["GRID4"], axes=[1], keepdims=1)   # (1,1,30,30) f32
    nd("Greater", ["GRID4", "halff"], ["GRIDb4"])                # (1,1,30,30) bool
    nd("Reshape", ["GRIDb4", "sh3030"], ["GRID"])               # (30,30) bool
    nd("Slice", ["input", "s0", "s1", "s1"], ["bg4"])             # (1,1,30,30) channel0
    # rowany/colany = per-row/col nonbg presence. Computed via 1D reductions (no 2D M4):
    #   nonbg count = (sum of all channels) - (bg channel); reduce each separately.
    nd("ReduceSum", ["GRID4"], ["rowG"], axes=[0, 1, 3], keepdims=0)  # (30,) f32
    nd("ReduceSum", ["bg4"], ["rowB"], axes=[0, 1, 3], keepdims=0)
    nd("Sub", ["rowG", "rowB"], ["rowcnt"])                          # (30,) nonbg count
    nd("Greater", ["rowcnt", "half"], ["rowanyb"])
    nd("Cast", ["rowanyb"], ["rowany"], to=F)                        # (30,) 0/1
    nd("ReduceSum", ["GRID4"], ["colG"], axes=[0, 1, 2], keepdims=0)
    nd("ReduceSum", ["bg4"], ["colB"], axes=[0, 1, 2], keepdims=0)
    nd("Sub", ["colG", "colB"], ["colcnt"])
    nd("Greater", ["colcnt", "half"], ["colanyb"])
    nd("Cast", ["colanyb"], ["colany"], to=F)
    # rin = run mask; irow = run eroded by 2 (inner-block rows). Same for cols.
    # cumf is the 1-based position within the contiguous run; erode-by-2 keeps cumf>=3 & cumr>=3.
    nd("CumSum", ["rowany", "ax0"], ["rcf"])
    nd("CumSum", ["rowany", "ax0"], ["rcr"], reverse=1)
    nd("Greater", ["rcf", "half"], ["rcfb"])
    nd("Greater", ["rcr", "half"], ["rcrb"])
    nd("And", ["rcfb", "rcrb"], ["rin"])                        # bool (30,)
    nd("Greater", ["rcf", "two5"], ["rcfe"])
    nd("Greater", ["rcr", "two5"], ["rcre"])
    nd("And", ["rcfe", "rcre"], ["irow"])                      # bool (30,) inner rows
    nd("CumSum", ["colany", "ax0"], ["ccf"])
    nd("CumSum", ["colany", "ax0"], ["ccr"], reverse=1)
    nd("Greater", ["ccf", "half"], ["ccfb"])
    nd("Greater", ["ccr", "half"], ["ccrb"])
    nd("And", ["ccfb", "ccrb"], ["cin"])
    nd("Greater", ["ccf", "two5"], ["ccfe"])
    nd("Greater", ["ccr", "two5"], ["ccre"])
    nd("And", ["ccfe", "ccre"], ["icol"])                     # bool (30,) inner cols

    # box (30,30) = rin (col) & cin (row); used for BORD
    nd("Reshape", ["rin", "shcol"], ["rinC"])                  # (30,1) bool
    nd("Reshape", ["cin", "shrow"], ["cinR"])                  # (1,30) bool
    nd("And", ["rinC", "cinR"], ["box"])                       # (30,30) bool

    # ---- Fidx (color at inner corner r0+2,c0+2) and Bidx (the other present nonbg color) ----
    # r0 = first 1 in rowany, c0 = first 1 in colany (ArgMax returns first max).
    nd("ArgMax", ["rowany"], ["r0"], axis=0, keepdims=1)       # (1,) int64
    nd("ArgMax", ["colany"], ["c0"], axis=0, keepdims=1)       # (1,)
    nd("Add", ["r0", "two"], ["r2"])                           # r0+2
    nd("Add", ["c0", "two"], ["c2"])                           # c0+2
    # inner-corner color vec at (r0+2,c0+2) -> always fill
    nd("Gather", ["input", "r2"], ["Xr2"], axis=2)            # (1,10,1,30)
    nd("Gather", ["Xr2", "c2"], ["Fcell"], axis=3)            # (1,10,1,1)
    nd("Reshape", ["Fcell", "sh10"], ["Fvec"])                # (10,) 0/1 fill onehot
    nd("Greater", ["Fvec", "half"], ["Fvecb"])
    nd("ArgMax", ["Fvec"], ["Fidx"], axis=0, keepdims=0)
    nd("Cast", ["Fidx"], ["Fidxf"], to=TensorProto.UINT8)
    # present nonbg channels; Bidx = present & not fill & not bg
    nd("ReduceSum", ["input"], ["pov"], axes=[0, 2, 3], keepdims=0)  # (10,)
    nd("Greater", ["pov", "half"], ["presb"])                 # bool (10,)
    nd("Not", ["Fvecb"], ["notFvecb"])
    nd("And", ["presb", "notFvecb"], ["Bvecb0"])
    nd("And", ["Bvecb0", "notbg"], ["Bvecb"])                 # bool (10,)
    nd("Cast", ["Bvecb"], ["Bvecf"], to=F)
    nd("ArgMax", ["Bvecf"], ["Bidx"], axis=0, keepdims=0)
    nd("Cast", ["Bidx"], ["Bidxf"], to=TensorProto.UINT8)

    # ---- FILL map (30,30) bool = input channel Fidx ----
    nd("Gather", ["input", "Fidx"], ["FILL4"], axis=1)         # (1,30,30) f32 (0/1)
    nd("Cast", ["FILL4"], ["FILL4h"], to=H16)
    nd("Reshape", ["FILL4h", "sh3030"], ["FILLh"])            # (30,30) fp16 (0/1)

    # ---- ~irow, ~icol (irow/icol computed above as 1D run-erosions) ----
    nd("Not", ["irow"], ["notir"])
    nd("Not", ["icol"], ["notic"])

    # FILLh (fp16, shared) used for the two stripe detections via MatMul contractions.
    # ---- scol (top/bottom bumps): frame-ring rows (rin&~irow) dotted into FILL per column ----
    nd("And", ["rin", "notir"], ["frRowb"])                    # (30,) bool ring rows
    nd("Cast", ["frRowb"], ["frRowf"], to=H16)
    nd("Reshape", ["frRowf", "shrow"], ["frRowR"])             # (1,30)
    nd("MatMul", ["frRowR", "FILLh"], ["scol_s"])              # (1,30) per-col count
    nd("Greater", ["scol_s", "half16"], ["scol2d"])            # (1,30) bool
    nd("Reshape", ["scol2d", "sh30v"], ["scol"])               # (30,)
    # ---- srow (left/right bumps): side-ring cols (cin&~icol) dotted into FILL per row ----
    nd("And", ["cin", "notic"], ["frColb"])                    # (30,) bool side cols
    nd("Cast", ["frColb"], ["frColf"], to=H16)
    nd("Reshape", ["frColf", "shcol"], ["frColC"])             # (30,1)
    nd("MatMul", ["FILLh", "frColC"], ["srow_s"])              # (30,1) per-row count
    nd("Greater", ["srow_s", "half16"], ["srow2d"])            # (30,1) bool
    nd("Reshape", ["srow2d", "sh30v"], ["srow"])               # (30,)

    # ---- class-3, fil_inbox, FIL, BORD (all bool) ----
    nd("Not", ["srow"], ["notsrow"])
    nd("Not", ["scol"], ["notscol"])
    nd("And", ["irow", "notsrow"], ["rc3"])
    nd("And", ["icol", "notscol"], ["cc3"])
    nd("Reshape", ["rc3", "shcol"], ["rc3C"])
    nd("Reshape", ["cc3", "shrow"], ["cc3R"])
    nd("And", ["rc3C", "cc3R"], ["fil_inbox"])                 # (30,30) bool

    nd("Not", ["rin"], ["notrin"])
    nd("Reshape", ["notrin", "shcol"], ["notrinC"])
    nd("Reshape", ["scol", "shrow"], ["scolR"])
    nd("And", ["notrinC", "scolR"], ["projTB"])
    nd("Not", ["cin"], ["notcin"])
    nd("Reshape", ["notcin", "shrow"], ["notcinR"])
    nd("Reshape", ["srow", "shcol"], ["srowC"])
    nd("And", ["srowC", "notcinR"], ["projLR"])
    nd("Or", ["fil_inbox", "projTB"], ["fAo"])
    nd("Or", ["fAo", "projLR"], ["fBo"])
    nd("And", ["fBo", "GRID"], ["FILm"])                       # bool (30,30)

    # box is always inside the grid, so BORD needs no extra &GRID.
    nd("Not", ["fil_inbox"], ["notfilin"])
    nd("And", ["box", "notfilin"], ["BORDm"])                  # bool (30,30)

    # ---- CMAP (30,30) fp16 color-id: bg=0, fill=Fidx, border=Bidx, pad=255 ----
    nd("Where", ["GRID", "zero", "pad255"], ["cm0"])           # in-grid->0(bg), pad->255
    nd("Where", ["FILm", "Fidxf", "cm0"], ["cm1"])             # fill->Fidx
    nd("Where", ["BORDm", "Bidxf", "cm1"], ["CMAP"])           # border->Bidx
    nd("Reshape", ["CMAP", "sh1130"], ["CMAP4"])               # (1,1,30,30)
    nd("Equal", ["CMAP4", "rng10"], ["output"])               # (1,10,30,30) bool FREE

    graph = helper.make_graph(
        n, "t383_frame_bumps",
        [helper.make_tensor_value_info("input", F, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", B_, [1, 10, 30, 30])],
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
