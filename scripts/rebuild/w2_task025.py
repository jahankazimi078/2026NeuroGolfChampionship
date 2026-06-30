#!/usr/bin/env python
"""Task 25 minimal rebuild: isolated dots slide to their same-color full line.

Rule (verified 266/266 in numpy): a grid contains full-grid monochrome lines
(full rows OR full cols, never mixed within one grid; at most one line per
color, lines >=6 apart). Every isolated dot of a color that owns a line slides
perpendicular to that line until adjacent on the dot's own side (above-line dot
-> row rl-1, below -> rl+1; left -> col cl-1, right -> col cl+1). Dots with no
matching line are deleted. No within-color target collisions; no cross-color
overlap. Color routing is essential (color-agnostic gating wrong 4284x).

KEY GOLF IDEA: keep NO big (1,10,30,30) per-channel spatial tensor. All spatial
work happens on (30,30) value grids; the per-channel color matching is done with
batched MatMuls that contract the channel axis, producing only small tensors:

  present (30,30); rsum/csum per (c, row/col)
  rowline/colline (10,30)  full-line indicators per color
  above/below/left/right line masks (10,30) via CumSum
  Acol[c,dc] = sum_r aboveRow[c,r]*X[c,r,dc] > 0           (batched MatMul)
  Bcol/Lrowm/Rrowm analogously
  Lval = max(sum_c c*rowline[c,r], sum_c c*colline[c,dc]) * present   value grid
  up_val[r,dc] = sum_c (c*shiftUp(rowline)[c,r]) * Acol[c,dc]  (MatMul -> (30,30))
  dn/lf/rt_val analogously
  out = max(Lval, up,dn,lf,rt)   value grid (disjoint cells)
  out_masked = out where in-grid else -1
  output = Equal(out_masked, [0..9])   bool (1,10,30,30)  FREE
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task025.onnx"
TASK = 25
F32 = TensorProto.FLOAT


def ci64(name, arr):
    return numpy_helper.from_array(np.array(arr, np.int64), name)


def cf32(name, arr):
    return numpy_helper.from_array(np.array(arr, np.float32), name)


def build():
    init = []
    nodes = []
    add = nodes.append

    def c(t):
        init.append(t)

    F16 = TensorProto.FLOAT16

    def cf16(name, arr):
        return numpy_helper.from_array(np.array(arr, np.float16), name)

    c(cf32("half", 0.5))
    c(cf16("CHr", np.arange(10, dtype=np.float16).reshape(10, 1)))   # (10,1) color weights fp16
    c(cf16("rng10", np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1)))  # output decode fp16
    c(ci64("m30x30", [30, 30]))

    # ---- sums / present / line vectors ----
    add(helper.make_node("ReduceSum", ["input"], ["present_s"], axes=[1], keepdims=1))  # (1,1,30,30)
    add(helper.make_node("ReduceSum", ["input"], ["rsum"], axes=[3], keepdims=0))       # (1,10,30)
    add(helper.make_node("ReduceSum", ["input"], ["csum"], axes=[2], keepdims=0))       # (1,10,30)
    add(helper.make_node("ReduceSum", ["present_s"], ["psum_r"], axes=[3], keepdims=0))  # (1,1,30)
    add(helper.make_node("ReduceSum", ["present_s"], ["psum_c"], axes=[2], keepdims=0))  # (1,1,30)
    add(helper.make_node("Greater", ["present_s", "half"], ["present_b4"]))             # (1,1,30,30) bool
    add(helper.make_node("Reshape", ["present_b4", "m30x30"], ["present_b"]))           # (30,30) bool

    # rowline (1,10,30): rsum==psum_r & rsum>0 ; colline (1,10,30): csum==psum_c & csum>0
    add(helper.make_node("Equal", ["rsum", "psum_r"], ["req"]))
    add(helper.make_node("Greater", ["rsum", "half"], ["rpos"]))
    add(helper.make_node("And", ["req", "rpos"], ["rowline_b"]))
    add(helper.make_node("Cast", ["rowline_b"], ["rowline"], to=F32))                   # (1,10,30)
    add(helper.make_node("Equal", ["csum", "psum_c"], ["ceq"]))
    add(helper.make_node("Greater", ["csum", "half"], ["cpos"]))
    add(helper.make_node("And", ["ceq", "cpos"], ["colline_b"]))
    add(helper.make_node("Cast", ["colline_b"], ["colline"], to=F32))                   # (1,10,30)

    # ---- above/below/left/right line masks via CumSum over the 30 axis (axis=2) ----
    # "line strictly below row r" == cum_below(inclusive) > rowline (single line per color),
    # so use Greater(cum, rowline) directly -- no Sub tensors needed.
    c(ci64("ax2", 2))
    add(helper.make_node("CumSum", ["rowline", "ax2"], ["cum_above"]))
    add(helper.make_node("CumSum", ["rowline", "ax2"], ["cum_below"], reverse=1))
    add(helper.make_node("Greater", ["cum_below", "rowline"], ["aboveRow_b"]))
    add(helper.make_node("Greater", ["cum_above", "rowline"], ["belowRow_b"]))
    add(helper.make_node("CumSum", ["colline", "ax2"], ["cum_left"]))
    add(helper.make_node("CumSum", ["colline", "ax2"], ["cum_right"], reverse=1))
    add(helper.make_node("Greater", ["cum_right", "colline"], ["leftLine_b"]))
    add(helper.make_node("Greater", ["cum_left", "colline"], ["rightLine_b"]))

    # Batched MatMul against the FREE input (1,10,30,30) directly (dims 0,1 = batch),
    # so no big reshaped copy of X is ever materialized. Reshape the BOOL mask (cheap,
    # 300 B) to matmul shape, then Cast to fp32 -- the only 1200 B copy is the matmul
    # operand itself, avoiding a separate fp32 reshape.
    # Acol[c,dc] = sum_r aboveRow[c,r]*X[c,r,dc]: (1,10,1,30)@(1,10,30,30)->(1,10,1,30)
    c(ci64("m1x10x1x30", [1, 10, 1, 30]))
    c(ci64("m1x10x30x1", [1, 10, 30, 1]))

    def proj_col(mask_b, out):              # mask_b bool (1,10,30); -> (1,10,1,30) fp32
        rb = out + "_rb"
        add(helper.make_node("Reshape", [mask_b, "m1x10x1x30"], [rb]))                  # bool (1,10,1,30)
        rf = out + "_rf"
        add(helper.make_node("Cast", [rb], [rf], to=F32))                              # fp32 operand
        mm = out + "_mm"
        add(helper.make_node("MatMul", [rf, "input"], [mm]))                            # (1,10,1,30)
        add(helper.make_node("Greater", [mm, "half"], [out + "_b"]))
        add(helper.make_node("Cast", [out + "_b"], [out], to=F16))                      # (1,10,1,30) fp16

    proj_col("aboveRow_b", "Acol")
    proj_col("belowRow_b", "Bcol")

    # Lrowm[c,r] = sum_dc leftLine[c,dc]*X[c,r,dc]: (1,10,30,30)@(1,10,30,1)->(1,10,30,1)
    def proj_row(mask_b, out):              # mask_b bool (1,10,30); -> (1,10,30,1) fp32
        rb = out + "_rb"
        add(helper.make_node("Reshape", [mask_b, "m1x10x30x1"], [rb]))                  # bool (1,10,30,1)
        rf = out + "_rf"
        add(helper.make_node("Cast", [rb], [rf], to=F32))
        mm = out + "_mm"
        add(helper.make_node("MatMul", ["input", rf], [mm]))                            # (1,10,30,1)
        add(helper.make_node("Greater", [mm, "half"], [out + "_b"]))
        add(helper.make_node("Cast", [out + "_b"], [out], to=F16))                      # (1,10,30,1) fp16

    proj_row("leftLine_b", "Lrowm")
    proj_row("rightLine_b", "Rrowm")

    # ---- line value grid ----
    # Lval_row[r] = sum_c c*rowline[c,r]; broadcast over cols * present
    # rowline (1,10,30); weight by CHr-like over channel -> need sum over channel.
    # Use MatMul: CH(1,10) @ rowline(10,30)? rowline is (1,10,30). Reshape rowline->(10,30),
    # then CHrow(1,10) @ (10,30) -> (1,30) row colors.
    c(cf32("CHrow", np.arange(10, dtype=np.float32).reshape(1, 10)))                          # (1,10)
    add(helper.make_node("Reshape", ["rowline", "m10x30"], ["rowline2"]))               # (10,30)
    add(helper.make_node("MatMul", ["CHrow", "rowline2"], ["rowcolor"]))                # (1,30) color per row
    add(helper.make_node("Reshape", ["colline", "m10x30"], ["colline2"]))
    add(helper.make_node("MatMul", ["CHrow", "colline2"], ["colcolor"]))                # (1,30) color per col
    c(ci64("m10x30", [10, 30]))
    # broadcast to (30,30): rowcolor over columns (30,1), colcolor over rows (1,30); fp16
    c(ci64("rc_shape", [30, 1]))
    c(ci64("cc_shape", [1, 30]))
    add(helper.make_node("Reshape", ["rowcolor", "rc_shape"], ["rowcolor4_32"]))        # (30,1)
    add(helper.make_node("Reshape", ["colcolor", "cc_shape"], ["colcolor4_32"]))        # (1,30)
    add(helper.make_node("Cast", ["rowcolor4_32"], ["rowcolor4"], to=F16))
    add(helper.make_node("Cast", ["colcolor4_32"], ["colcolor4"], to=F16))
    # line value grid (30,30); outside-grid cells are overwritten by the final Where(-1)
    add(helper.make_node("Max", ["rowcolor4", "colcolor4"], ["Lval2d"]))                # (30,30) fp16

    # ---- contributions via MatMul over channel -> (30,30) value grids ----
    # shifts of rowline/colline over the 30 axis (axis=2). Use Slice+Concat (fp16).
    add(helper.make_node("Cast", ["rowline"], ["rowline16"], to=F16))
    add(helper.make_node("Cast", ["colline"], ["colline16"], to=F16))
    c(numpy_helper.from_array(np.zeros((1, 10, 1), np.float16), "zc"))
    c(ci64("dropL", [0, 0, 1]))
    c(ci64("keepL", [1, 10, 30]))
    c(ci64("dropR", [0, 0, 0]))
    c(ci64("upto29", [1, 10, 29]))
    c(ci64("axL", [0, 1, 2]))

    def shiftMinus(v, out):   # content to lower index: drop idx0, append zero -> row rl-1 gets line
        add(helper.make_node("Slice", [v, "dropL", "keepL", "axL"], [out + "_s"]))
        add(helper.make_node("Concat", [out + "_s", "zc"], [out], axis=2))

    def shiftPlus(v, out):    # content to higher index: drop last, prepend zero
        add(helper.make_node("Slice", [v, "dropR", "upto29", "axL"], [out + "_s"]))
        add(helper.make_node("Concat", ["zc", out + "_s"], [out], axis=2))

    shiftMinus("rowline16", "sUpRL")    # (1,10,30) row rl-1
    shiftPlus("rowline16", "sDnRL")     # row rl+1
    shiftMinus("colline16", "sLfCL")    # col cl-1
    shiftPlus("colline16", "sRtCL")     # col cl+1

    # Wup[c,r] = c*sUpRL[c,r]; up_val[r,dc] = sum_c Wup[c,r]*Acol[c,dc] = Wup^T @ Acol
    # Reshape sUpRL -> (10,30); multiply by CHr (10,1) -> (10,30); transpose -> (30,10);
    # Acol reshape -> (10,30); MatMul (30,10)@(10,30) -> (30,30).
    def contrib_col(shift_v, gate, out):    # -> (30,30) [r,dc]
        s2 = out + "_s2"
        add(helper.make_node("Reshape", [shift_v, "m10x30"], [s2]))                     # (10,30)
        w = out + "_w"
        add(helper.make_node("Mul", [s2, "CHr"], [w]))                                  # (10,30) weighted
        wt = out + "_wt"
        add(helper.make_node("Transpose", [w], [wt], perm=[1, 0]))                      # (30,10)
        g2 = out + "_g2"
        add(helper.make_node("Reshape", [gate, "m10x30"], [g2]))                        # (10,30)
        add(helper.make_node("MatMul", [wt, g2], [out]))                                # (30,30)

    contrib_col("sUpRL", "Acol", "up_val")
    contrib_col("sDnRL", "Bcol", "dn_val")

    # Wlf[c,dc] = c*sLfCL[c,dc]; lf_val[r,dc]= sum_c Wlf[c,dc]*Lrowm[c,r] = Lrowm^T(30,10)@Wlf(10,30)
    def contrib_row(shift_v, gate, out):    # -> (30,30) [r,dc]
        s2 = out + "_s2"
        add(helper.make_node("Reshape", [shift_v, "m10x30"], [s2]))                     # (10,30) [c,dc]
        w = out + "_w"
        add(helper.make_node("Mul", [s2, "CHr"], [w]))                                  # (10,30)
        g2 = out + "_g2"
        add(helper.make_node("Reshape", [gate, "m10x30"], [g2]))                        # (10,30) [c,r]
        gt = out + "_gt"
        add(helper.make_node("Transpose", [g2], [gt], perm=[1, 0]))                     # (30,10) [r,c]
        add(helper.make_node("MatMul", [gt, w], [out]))                                 # (30,30) [r,dc]

    contrib_row("sLfCL", "Lrowm", "lf_val")
    contrib_row("sRtCL", "Rrowm", "rt_val")

    # ---- combine value grids in (30,30) ----
    add(helper.make_node("Max", ["Lval2d", "up_val"], ["m1"]))
    add(helper.make_node("Max", ["m1", "dn_val"], ["m2"]))
    add(helper.make_node("Max", ["m2", "lf_val"], ["m3"]))
    add(helper.make_node("Max", ["m3", "rt_val"], ["outval"]))                          # (30,30)

    # mask outside grid to a sentinel via Where(present, outval, -1)
    c(cf16("sent", -1.0))
    add(helper.make_node("Where", ["present_b", "outval", "sent"], ["outmask2d"]))      # (30,30) fp16
    # (30,30) Equal-broadcasts against rng10 (1,10,1,1) -> (1,10,30,30); no reshape needed
    add(helper.make_node("Equal", ["outmask2d", "rng10"], ["output"]))                  # (1,10,30,30) bool

    graph = helper.make_graph(
        nodes, "t025_lines",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
