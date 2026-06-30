#!/usr/bin/env python3
"""Task 238 minimal rebuild: framed-shape distance coloring.

Rule (verified 266/266 in numpy over train+test+arc-gen):
  The input has two objects: a square colored RING (frame) of 4 distinct
  colors (top/bottom/left/right bars; size H in {5,6,7}) and an 8-colored
  SHAPE that exactly fills the frame's (H-2)x(H-2) interior. The output is
  the frame ring placed at the grid origin (0,0). Each interior cell (y,x):
    - if the shape has an 8 there: colour it by the UNIQUELY nearest border
      (min of dt=y, db=H-1-y, dl=x, dr=H-1-x). If that minimum is a tie
      (>=2 sides equidistant) the cell stays 8.
    - if the shape is empty there: the cell is 0.

ONNX graph (opset 12, ir_version 8). Works entirely on small 30x30 planes
with shift via constructed permutation matrices and MatMul; no per-channel
tensor explosion. Final per-channel Equal builds the (free) bool output.

Translation to origin uses, for a 1-D presence mask, a shift matrix
  S[i,j] = ((j - i) == k),  k = #leading zeros = sum((cumsum(mask)==0)).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task238.onnx"
TASK = 238
N = 30


def build():
    f = np.float16  # fp16 intermediates halve memory; ORT supports the kernels used
    W = 7  # work window (max frame size is 7); assembly runs on WxW
    # full-size helpers (N) for shift matrices
    R = np.arange(N).reshape(N, 1).astype(f).reshape(1, 1, N, 1)  # row idx
    Cc = np.arange(N).reshape(1, N).astype(f).reshape(1, 1, 1, N)  # col idx
    # work-window coordinate grids (1,1,W,W)
    ys = (np.arange(W).reshape(W, 1) * np.ones((1, W))).astype(f).reshape(1, 1, W, W)
    xs = (np.arange(W).reshape(1, W) * np.ones((W, 1))).astype(f).reshape(1, 1, W, W)
    arangeW = np.arange(W).astype(f).reshape(1, 1, 1, W)

    init = [
        numpy_helper.from_array(ys, "ys"),
        numpy_helper.from_array(xs, "xs"),
        numpy_helper.from_array(
            np.arange(W).astype(f).reshape(1, 1, W, 1), "Rrow7"),
        numpy_helper.from_array(
            np.arange(W).astype(f).reshape(1, 1, 1, W), "Ccol7"),
        numpy_helper.from_array(np.array(0.0, f), "f0"),
        numpy_helper.from_array(np.array(1.0, f), "f1"),
        numpy_helper.from_array(np.array(8.0, f), "f8"),
        numpy_helper.from_array(np.array(2, np.int64), "axis2"),
        numpy_helper.from_array(np.array(3, np.int64), "axis3"),
        numpy_helper.from_array(
            np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], f).reshape(1, 10, 1, 1), "chanI"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "chan_w"),
        # pad (1,10,W,W) bool one-hot up to (1,10,N,N) on bottom/right with False
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, N - W, N - W], np.int64), "padOH"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(0, np.int32), "i0"),
        # output-cropped constant difference matrices for shift construction.
        # DIFF (1,1,W,N): row shift matrix only needs first W output rows.
        # CDIFF (1,1,N,W): col (transpose) shift matrix only needs first W output cols.
        numpy_helper.from_array(
            (np.arange(N).reshape(1, 1, 1, N) - np.arange(W).reshape(1, 1, W, 1)
             ).astype(f), "DIFF"),
        numpy_helper.from_array(
            (np.arange(N).reshape(1, 1, N, 1) - np.arange(W).reshape(1, 1, 1, W)
             ).astype(f), "CDIFF"),
    ]

    nodes = []

    def n(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))

    # ---- color plane gp (1,1,N,N) via 1x1 Conv ----
    # Conv in fp32 on the FREE input (no fp16 input copy), then cast to fp16.
    # padding cells -> gp=0; grid background -> gp=0; both excluded by gp!=0 below,
    # so no separate "present" mask is needed.
    n("Conv", ["input", "chan_w"], ["gp32"])  # (1,1,N,N) fp32
    n("Cast", ["gp32"], ["gp"], to=TensorProto.FLOAT16)

    # ---- frame mask: gp!=0 & gp!=8 ----
    n("Equal", ["gp", "f0"], ["is0"])
    n("Equal", ["gp", "f8"], ["is8"])
    n("Or", ["is0", "is8"], ["is0or8"])
    n("Not", ["is0or8"], ["framb"])
    n("Cast", ["framb"], ["fmf"], to=TensorProto.FLOAT16)  # frame mask float

    # ---- shift matrices for frame: rows / cols ----
    # frame row presence (1,1,N,1): >0 where any frame cell in that row
    n("ReduceSum", ["fmf"], ["fr_rows0"], axes=[3], keepdims=1)  # (1,1,N,1)
    n("ReduceSum", ["fmf"], ["fr_cols0"], axes=[2], keepdims=1)  # (1,1,1,N)
    # convert to 0/1
    n("Greater", ["fr_rows0", "f0"], ["frb_rows"])
    n("Cast", ["frb_rows"], ["frm_rows"], to=TensorProto.FLOAT16)  # (1,1,N,1)
    n("Greater", ["fr_cols0", "f0"], ["frb_cols"])
    n("Cast", ["frb_cols"], ["frm_cols"], to=TensorProto.FLOAT16)  # (1,1,1,N)

    # k_rows = sum(cumsum(rowmask)==0). cumsum along axis2.
    _shift_mat("frm_rows", 2, "Sr", n)   # (1,1,N,N) selects rows
    _shift_mat_cols("frm_cols", 3, "Sc", n)  # (1,1,N,N) selects cols (as Sc to multiply on right via transpose handled inside)

    # frame colors plane translated to origin (output-cropped to WxW):
    # fg7 = Sr(W,N) @ (gp*fmf)(N,N) @ ScT(N,W)
    n("Mul", ["gp", "fmf"], ["fcol"])
    n("MatMul", ["Sr", "fcol"], ["fg1"])  # (1,1,W,N)
    n("MatMul", ["fg1", "ScT"], ["fg7"])  # (1,1,W,W)

    # ---- shape mask translated, then shifted to interior (1,1) ----
    # shape mask = is8 as float
    n("Cast", ["is8"], ["smf0"], to=TensorProto.FLOAT16)
    # but is8 includes ONLY shape (color 8) cells that are present; padding all-zero
    # input has no channel set, so is8 there is gp==0? No: gp==0 there too. is8 = gp==8 -> false in pad. ok
    n("ReduceSum", ["smf0"], ["sm_rows0"], axes=[3], keepdims=1)
    n("ReduceSum", ["smf0"], ["sm_cols0"], axes=[2], keepdims=1)
    n("Greater", ["sm_rows0", "f0"], ["smb_rows"])
    n("Cast", ["smb_rows"], ["smm_rows"], to=TensorProto.FLOAT16)
    n("Greater", ["sm_cols0", "f0"], ["smb_cols"])
    n("Cast", ["smb_cols"], ["smm_cols"], to=TensorProto.FLOAT16)
    # shift shape directly to interior origin (1,1): subtract 1 from the shift k
    _shift_mat("smm_rows", 2, "Ssr", n, kadj="f1")
    _shift_mat_cols("smm_cols", 3, "Ssc", n, kadj="f1")
    n("MatMul", ["Ssr", "smf0"], ["sh0a"])  # (1,1,W,N)
    n("MatMul", ["sh0a", "SscT"], ["sh7"])  # (1,1,W,W) shape at interior origin (1,1)

    # ---- H scalar ----
    n("ReduceSum", ["frm_rows"], ["Hs"], axes=[2], keepdims=1)  # (1,1,1,1)
    # Hm1 = H-1
    n("Sub", ["Hs", "f1"], ["Hm1"])

    # border colors (scalars broadcast); extracted from fg7 (WxW) selection masks.
    # top = max over fg7 row 0
    n("Equal", ["Rrow7", "f0"], ["e0row_b"])  # (1,1,W,1)
    n("Cast", ["e0row_b"], ["e0row"], to=TensorProto.FLOAT16)
    n("Mul", ["fg7", "e0row"], ["fg_r0m"])
    n("ReduceSum", ["fg_r0m"], ["fg_row0"], axes=[2], keepdims=1)  # (1,1,1,W)
    n("ReduceMax", ["fg_row0"], ["top"], axes=[3], keepdims=1)  # (1,1,1,1)
    # left = max over fg7 col 0
    n("Equal", ["Ccol7", "f0"], ["e0col_b"])
    n("Cast", ["e0col_b"], ["e0col"], to=TensorProto.FLOAT16)
    n("Mul", ["fg7", "e0col"], ["fg_c0m"])
    n("ReduceSum", ["fg_c0m"], ["fg_col0"], axes=[3], keepdims=1)  # (1,1,W,1)
    n("ReduceMax", ["fg_col0"], ["left"], axes=[2], keepdims=1)
    # bot = max over fg7 row (H-1)
    n("Equal", ["Rrow7", "Hm1"], ["eH1row_b"])
    n("Cast", ["eH1row_b"], ["eH1row"], to=TensorProto.FLOAT16)
    n("Mul", ["fg7", "eH1row"], ["fg_rHm"])
    n("ReduceSum", ["fg_rHm"], ["fg_rowH"], axes=[2], keepdims=1)
    n("ReduceMax", ["fg_rowH"], ["bot"], axes=[3], keepdims=1)
    # right = max over fg7 col (H-1)
    n("Equal", ["Ccol7", "Hm1"], ["eH1col_b"])
    n("Cast", ["eH1col_b"], ["eH1col"], to=TensorProto.FLOAT16)
    n("Mul", ["fg7", "eH1col"], ["fg_cHm"])
    n("ReduceSum", ["fg_cHm"], ["fg_colH"], axes=[3], keepdims=1)
    n("ReduceMax", ["fg_colH"], ["right"], axes=[2], keepdims=1)

    # ---- distances and winner color ----
    # dt=ys, dl=xs, db=Hm1-ys, dr=Hm1-xs
    n("Sub", ["Hm1", "ys"], ["db"])
    n("Sub", ["Hm1", "xs"], ["dr"])
    n("Min", ["ys", "db"], ["m1"])
    n("Min", ["xs", "dr"], ["m2"])
    n("Min", ["m1", "m2"], ["mmin"])
    n("Equal", ["ys", "mmin"], ["et_b"])
    n("Equal", ["db", "mmin"], ["eb_b"])
    n("Equal", ["xs", "mmin"], ["el_b"])
    n("Equal", ["dr", "mmin"], ["er_b"])
    n("Cast", ["et_b"], ["et"], to=TensorProto.FLOAT16)
    n("Cast", ["eb_b"], ["eb"], to=TensorProto.FLOAT16)
    n("Cast", ["el_b"], ["el"], to=TensorProto.FLOAT16)
    n("Cast", ["er_b"], ["er"], to=TensorProto.FLOAT16)
    n("Add", ["et", "eb"], ["c1"])
    n("Add", ["el", "er"], ["c2"])
    n("Add", ["c1", "c2"], ["cnt"])
    # colorsum = et*top+eb*bot+el*left+er*right
    n("Mul", ["et", "top"], ["p1"])
    n("Mul", ["eb", "bot"], ["p2"])
    n("Mul", ["el", "left"], ["p3"])
    n("Mul", ["er", "right"], ["p4"])
    n("Add", ["p1", "p2"], ["ps1"])
    n("Add", ["p3", "p4"], ["ps2"])
    n("Add", ["ps1", "ps2"], ["colorsum"])
    # unique = (cnt==1)
    n("Equal", ["cnt", "f1"], ["uniq_b"])
    n("Cast", ["uniq_b"], ["uniq"], to=TensorProto.FLOAT16)
    # interior_color = uniq*colorsum + (1-uniq)*8
    n("Mul", ["uniq", "colorsum"], ["ic1"])
    n("Sub", ["f1", "uniq"], ["noun"])
    n("Mul", ["noun", "f8"], ["ic2"])
    n("Add", ["ic1", "ic2"], ["interior_color"])

    # interior region: ys>0 & ys<H-1 & xs>0 & xs<H-1
    n("Greater", ["ys", "f0"], ["yg0"])
    n("Less", ["ys", "Hm1"], ["ylH"])
    n("Greater", ["xs", "f0"], ["xg0"])
    n("Less", ["xs", "Hm1"], ["xlH"])
    n("And", ["yg0", "ylH"], ["yint"])
    n("And", ["xg0", "xlH"], ["xint"])
    n("And", ["yint", "xint"], ["interior_b"])
    n("Cast", ["interior_b"], ["interior"], to=TensorProto.FLOAT16)
    n("Not", ["interior_b"], ["ext_b"])
    n("Cast", ["ext_b"], ["ext"], to=TensorProto.FLOAT16)

    # val = interior * sh7 * interior_color
    n("Mul", ["interior", "sh7"], ["v1"])
    n("Mul", ["v1", "interior_color"], ["val"])
    # out = fg7*ext + val
    n("Mul", ["fg7", "ext"], ["ring"])
    n("Add", ["ring", "val"], ["outp"])  # (1,1,W,W) color plane

    # region: ys<H & xs<H
    n("Less", ["ys", "Hs"], ["yreg"])
    n("Less", ["xs", "Hs"], ["xreg"])
    n("And", ["yreg", "xreg"], ["region_b"])
    n("Cast", ["region_b"], ["region"], to=TensorProto.FLOAT16)
    # set out to -1 outside region so no channel (incl 0) fires
    # out_masked = out*region + (region-1)  -> where region=0 -> -1; region=1 -> out
    n("Sub", ["region", "f1"], ["regm1"])  # 0 inside, -1 outside
    n("Mul", ["outp", "region"], ["outr"])
    n("Add", ["outr", "regm1"], ["outm"])  # (1,1,W,W)

    # one-hot on the small WxW plane: chW[c] = (outm == c) -> (1,10,W,W) bool
    n("Equal", ["outm", "chanI"], ["chW_b"])  # (1,10,W,W) bool
    n("Cast", ["chW_b"], ["chW"], to=TensorProto.UINT8)  # (1,10,W,W) uint8
    # pad up to (1,10,N,N) with 0; this Pad output is the (free) graph output
    n("Pad", ["chW", "padOH", "u0"], ["output"])  # (1,10,N,N) uint8

    graph = helper.make_graph(
        nodes, "t238_frameshape",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, N, N])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, N, N])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.save(model, OUT)
    return model


# helper builders for shift matrices, appended into node list
def _shift_mat(rowmask_name, axis, out_name, n, kadj=None):
    """Build (1,1,N,N) shift matrix selecting rows from a (1,1,N,1) row mask.
    S[i,j] = ((j-i)==k-kadj), k = #leading zeros along rows."""
    # cumsum along axis (rows). rowmask (1,1,N,1)
    n("Cast", [rowmask_name], ["mi_" + out_name], to=TensorProto.INT32)
    n("CumSum", ["mi_" + out_name, "axis2"], ["cs_" + out_name])
    # leading-zero indicator = (cs==0)
    n("Equal", ["cs_" + out_name, "i0"], ["lz_" + out_name + "_b"])
    n("Cast", ["lz_" + out_name + "_b"], ["lz_" + out_name], to=TensorProto.FLOAT16)
    n("ReduceSum", ["lz_" + out_name], ["k0_" + out_name], axes=[2], keepdims=1)  # (1,1,1,1)
    if kadj is not None:
        n("Sub", ["k0_" + out_name, kadj], ["k_" + out_name])
    else:
        n("Identity", ["k0_" + out_name], ["k_" + out_name])
    # S[i,j] = ((Ccol - Rrow) == k)  ; DIFF = Ccol-Rrow (constant)
    n("Equal", ["DIFF", "k_" + out_name], ["S_" + out_name + "_b"])
    n("Cast", ["S_" + out_name + "_b"], [out_name], to=TensorProto.FLOAT16)


def _shift_mat_cols(colmask_name, axis, out_name, n, kadj=None):
    """Build transpose-ready col shift matrix. colmask (1,1,1,N).
    We need ScT (1,1,N,N) such that  fg @ ScT  shifts columns left by k.
    In numpy fg @ Sc.T where Sc[i,j]=((j-i)==k). So ScT[a,b]=Sc[b,a]=((a-b)==k).
    Compute k from col mask leading zeros (cumsum along cols)."""
    n("Cast", [colmask_name], ["cmi_" + out_name], to=TensorProto.INT32)
    n("CumSum", ["cmi_" + out_name, "axis3"], ["ccs_" + out_name])
    n("Equal", ["ccs_" + out_name, "i0"], ["clz_" + out_name + "_b"])
    n("Cast", ["clz_" + out_name + "_b"], ["clz_" + out_name], to=TensorProto.FLOAT16)
    n("ReduceSum", ["clz_" + out_name], ["ck0_" + out_name], axes=[3], keepdims=1)  # (1,1,1,1)
    if kadj is not None:
        n("Sub", ["ck0_" + out_name, kadj], ["ck_" + out_name])
    else:
        n("Identity", ["ck0_" + out_name], ["ck_" + out_name])
    # ScT[a,b] = ((Rrow - Ccol) == k)  ; CDIFF = Rrow-Ccol (constant)
    n("Equal", ["CDIFF", "ck_" + out_name], ["ScT_" + out_name + "_b"])
    n("Cast", ["ScT_" + out_name + "_b"], [out_name + "T"], to=TensorProto.FLOAT16)


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
