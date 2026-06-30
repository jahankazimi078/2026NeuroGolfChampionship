#!/usr/bin/env python3
"""Task 394 minimal rebuild: fill the rectangular hole in a doubly-periodic grid.

Rule (verified 266/266 in numpy): the input grid is doubly periodic with period
(py, px), py,px in {1,2,3}. A rectangular block of cells is zeroed out (the hole).
The output is the reconstructed content of the hole, anchored at the top-left of
the 30x30 output frame (harness crops to the expected s x s size).

Algorithm (all ops on 30x30, period <= 3):
  Gv    = sum_k k * X[k]                 color value per cell (0 at hole+pad)
  known = 1 - X[0]                       1 where a real non-zero color sits
  grid bbox: every real row/col has a known cell (verified), so
     H = #rows with a known cell, W = #cols with a known cell
  inside = (r<H) & (c<W);  hole = inside & ~known
  r0 = first hole row, c0 = first hole col
  px = smallest p in {1,2,3} with no column-shift-by-p mismatch on known cells
  py = analogous for rows
  residue matrices Ry (py), Rx (px): Rp[a,b]=1 iff a%p==b%p (selected from 3 consts)
  rec = (Ry @ (known*Gv) @ Rx^T) / (Ry @ known @ Rx^T)     period reconstruction
  shift so (r0,c0)->(0,0): Sy[o,r]=[r==r0+o], Sx[o,c]=[c==c0+o]
  val = Sy @ rec @ Sx^T                  reconstructed hole content at top-left
  output[k] = relu(1-(k-val)^2) > 0      one-hot (output tensor is FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task394.onnx"
TASK = 394
N = 30


def Rmat(p):
    M = np.zeros((N, N), np.float32)
    for a in range(N):
        for b in range(N):
            if a % p == b % p:
                M[a, b] = 1.0
    return M


def build():
    ar = np.arange(N, dtype=np.float32)
    init = [
        numpy_helper.from_array(np.arange(10, dtype=np.float32).reshape(10, 1, 1), "kv"),
        numpy_helper.from_array(ar.reshape(N, 1), "col"),   # (30,1)
        numpy_helper.from_array(ar.reshape(1, N), "row"),   # (1,30)
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(1e-6, np.float32), "eps"),
        numpy_helper.from_array(Rmat(1), "R1"),
        numpy_helper.from_array(Rmat(2), "R2"),
        numpy_helper.from_array(Rmat(3), "R3"),
        numpy_helper.from_array(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "kv4"),
    ]
    nd = []

    def add(op, ins, outs, **kw):
        nd.append(helper.make_node(op, ins, outs, **kw))

    # Gv = sum_k k*X[k]  -> (1,30,30); known = 1 - X[:,0]
    add("Mul", ["input", "kv"], ["wx"])                 # (1,10,30,30)
    add("ReduceSum", ["wx"], ["Gv1"], axes=[1], keepdims=0)   # (1,30,30)
    add("Squeeze", ["Gv1"], ["Gv"], axes=[0])           # (30,30)
    add("ReduceSum", ["input"], ["pres1"], axes=[1], keepdims=0)  # (1,30,30) one-hot sum=1 real
    add("Squeeze", ["pres1"], ["known"], axes=[0])      # (30,30) 1 at real(any color incl hole? no)
    # NOTE: one-hot of a hole cell (value 0) -> channel0=1 -> sum=1, so 'known' here is
    # actually 'cell has a one-hot' which is 1 for hole AND real, 0 only for pad.
    # We need known = real non-zero = 1 - X[0]. Fix:
    add("Gather", ["input", "z0"], ["c0ch1"], axis=1)   # placeholder (replaced below)

    # ---- rebuild cleanly: drop the bad approach above; recompute known properly ----
    nd.clear()
    init2 = init + [numpy_helper.from_array(np.array([0], np.int64), "z0")]

    def Gv_known():
        add("Mul", ["input", "kv"], ["wx"])
        add("ReduceSum", ["wx"], ["Gv1"], axes=[1], keepdims=0)
        add("Squeeze", ["Gv1"], ["Gv"], axes=[0])              # (30,30) color value
        add("Gather", ["input", "z0"], ["ch0a"], axis=1)       # (1,1,30,30)
        add("Squeeze", ["ch0a"], ["ch0"], axes=[0, 1])         # (30,30) =1 at hole+pad
        add("Sub", ["one", "ch0"], ["known"])                  # (30,30) 1 at real nonzero

    Gv_known()

    # grid bbox: H = #rows with known; W = #cols with known
    add("ReduceSum", ["known"], ["rcnt"], axes=[1], keepdims=0)   # (30,) per-row count
    add("ReduceSum", ["known"], ["ccnt"], axes=[0], keepdims=0)   # (30,)
    add("Greater", ["rcnt", "half"], ["rhas"])                    # (30,) bool
    add("Greater", ["ccnt", "half"], ["chas"])
    add("Cast", ["rhas"], ["rhasf"], to=TensorProto.FLOAT)
    add("Cast", ["chas"], ["chasf"], to=TensorProto.FLOAT)
    add("ReduceSum", ["rhasf"], ["Hs"], axes=[0], keepdims=0)     # scalar H
    add("ReduceSum", ["chasf"], ["Ws"], axes=[0], keepdims=0)     # scalar W
    # inside = (col<H)?  rows index = ar; inrow[r]=ar[r]<H
    add("Less", ["col", "Hs"], ["inrowb"])     # (30,1) using 'col' as the index vector
    add("Less", ["row", "Ws"], ["incolb"])     # (1,30)
    add("Cast", ["inrowb"], ["inrowf"], to=TensorProto.FLOAT)
    add("Cast", ["incolb"], ["incolf"], to=TensorProto.FLOAT)
    add("Mul", ["inrowf", "incolf"], ["inside"])   # (30,30)
    # hole = inside * (1-known)
    add("Sub", ["one", "known"], ["nk"])
    add("Mul", ["inside", "nk"], ["hole"])         # (30,30)
    # r0 = first hole row ; holerow[r] = max over cols
    add("ReduceMax", ["hole"], ["holerow"], axes=[1], keepdims=0)  # (30,)
    add("ReduceMax", ["hole"], ["holecol"], axes=[0], keepdims=0)  # (30,)
    # r0 = 30 - max((30-r)*holerow)
    add("Sub", ["c30", "colv"], ["rev"])   # (30,) = 30 - r
    add("Mul", ["rev", "holerow"], ["rr"])
    add("ReduceMax", ["rr"], ["rrmax"], axes=[0], keepdims=0)
    add("Sub", ["c30", "rrmax"], ["r0"])   # scalar
    add("Mul", ["rev", "holecol"], ["cc"])
    add("ReduceMax", ["cc"], ["ccmax"], axes=[0], keepdims=0)
    add("Sub", ["c30", "ccmax"], ["c0"])   # scalar

    # period detection. column mismatch for shift p:
    #   mism_p = sum over r,c of known[c]&known[c+p]&(Gv[c]!=Gv[c+p])
    # build via slices.
    def colmis(p, tag):
        add("Slice", ["Gv", f"s0", f"e{N-p}", "ax1"], [f"ga{tag}"])
        add("Slice", ["Gv", f"s{p}", f"e{N}", "ax1"], [f"gb{tag}"])
        add("Slice", ["known", f"s0", f"e{N-p}", "ax1"], [f"ka{tag}"])
        add("Slice", ["known", f"s{p}", f"e{N}", "ax1"], [f"kb{tag}"])
        add("Sub", [f"ga{tag}", f"gb{tag}"], [f"df{tag}"])
        add("Abs", [f"df{tag}"], [f"ad{tag}"])
        add("Greater", [f"ad{tag}", "half"], [f"ne{tag}"])
        add("Cast", [f"ne{tag}"], [f"nef{tag}"], to=TensorProto.FLOAT)
        add("Mul", [f"ka{tag}", f"kb{tag}"], [f"kk{tag}"])
        add("Mul", [f"kk{tag}", f"nef{tag}"], [f"mm{tag}"])
        add("ReduceSum", [f"mm{tag}"], [f"sum{tag}"], axes=[0, 1], keepdims=0)

    def rowmis(p, tag):
        add("Slice", ["Gv", f"s0", f"e{N-p}", "ax0"], [f"ga{tag}"])
        add("Slice", ["Gv", f"s{p}", f"e{N}", "ax0"], [f"gb{tag}"])
        add("Slice", ["known", f"s0", f"e{N-p}", "ax0"], [f"ka{tag}"])
        add("Slice", ["known", f"s{p}", f"e{N}", "ax0"], [f"kb{tag}"])
        add("Sub", [f"ga{tag}", f"gb{tag}"], [f"df{tag}"])
        add("Abs", [f"df{tag}"], [f"ad{tag}"])
        add("Greater", [f"ad{tag}", "half"], [f"ne{tag}"])
        add("Cast", [f"ne{tag}"], [f"nef{tag}"], to=TensorProto.FLOAT)
        add("Mul", [f"ka{tag}", f"kb{tag}"], [f"kk{tag}"])
        add("Mul", [f"kk{tag}", f"nef{tag}"], [f"mm{tag}"])
        add("ReduceSum", [f"mm{tag}"], [f"sum{tag}"], axes=[0, 1], keepdims=0)

    colmis(1, "cx1")
    colmis(2, "cx2")
    rowmis(1, "ry1")
    rowmis(2, "ry2")
    # px = 1 if sumcx1==0 else 2 if sumcx2==0 else 3
    # eq0 -> bool; px = 1 + (cx1!=0) + (cx1!=0 & cx2!=0)
    add("Greater", ["sumcx1", "half"], ["px_gt1"])   # px>1
    add("Greater", ["sumcx2", "half"], ["px_gt2t"])  # cx2 mismatched
    add("And", ["px_gt1", "px_gt2t"], ["px_gt2"])    # px>2 (==3)
    add("Cast", ["px_gt1"], ["pxg1f"], to=TensorProto.FLOAT)
    add("Cast", ["px_gt2"], ["pxg2f"], to=TensorProto.FLOAT)
    # masks: is1=1-g1 ; is2=g1*(1-g2); is3=g2
    add("Sub", ["one", "pxg1f"], ["px_is1"])
    add("Sub", ["pxg1f", "pxg2f"], ["px_is2"])   # g1 - g2 = g1*(1-g2) since g2 implies g1
    # px_is3 = pxg2f
    add("Greater", ["sumry1", "half"], ["py_gt1"])
    add("Greater", ["sumry2", "half"], ["py_gt2t"])
    add("And", ["py_gt1", "py_gt2t"], ["py_gt2"])
    add("Cast", ["py_gt1"], ["pyg1f"], to=TensorProto.FLOAT)
    add("Cast", ["py_gt2"], ["pyg2f"], to=TensorProto.FLOAT)
    add("Sub", ["one", "pyg1f"], ["py_is1"])
    add("Sub", ["pyg1f", "pyg2f"], ["py_is2"])

    # Rx = is1*R1 + is2*R2 + is3*R3
    add("Mul", ["R1", "px_is1"], ["rx1"])
    add("Mul", ["R2", "px_is2"], ["rx2"])
    add("Mul", ["R3", "pxg2f"], ["rx3"])
    add("Add", ["rx1", "rx2"], ["rx12"])
    add("Add", ["rx12", "rx3"], ["Rx"])
    add("Mul", ["R1", "py_is1"], ["ryy1"])
    add("Mul", ["R2", "py_is2"], ["ryy2"])
    add("Mul", ["R3", "pyg2f"], ["ryy3"])
    add("Add", ["ryy1", "ryy2"], ["ry12"])
    add("Add", ["ry12", "ryy3"], ["Ry"])

    # rec = (Ry @ (known*Gv) @ Rx^T) / (Ry @ known @ Rx^T)
    add("Mul", ["known", "Gv"], ["kg"])
    add("MatMul", ["Ry", "kg"], ["t1"])      # (30,30)
    add("MatMul", ["t1", "RxT"], ["num"])    # need Rx^T; R symmetric so RxT=Rx
    add("MatMul", ["Ry", "known"], ["t2"])
    add("MatMul", ["t2", "RxT"], ["den"])
    add("Add", ["den", "eps"], ["dene"])
    add("Div", ["num", "dene"], ["rec"])     # (30,30)

    # shift: Sy[o,r]=[r==r0+o]; rowidx=col(30,1)->compare to (colv+r0)
    # build target index per output row: ty[o] = r0 + o  ; Sy[o,r] = |col[r]-ty[o]|<0.5
    add("Add", ["colv", "r0"], ["ty"])       # (30,) target source row per out row
    add("Add", ["colv", "c0"], ["tx"])       # (30,)
    # Sy[o,r] : reshape ty->(30,1), col index r -> (1,30)
    add("Reshape", ["ty", "sh301"], ["ty2"])  # (30,1)
    add("Reshape", ["tx", "sh301"], ["tx2"])  # (30,1)
    add("Sub", ["ty2", "row"], ["dy"])        # (30,30) ty[o]-r
    add("Sub", ["tx2", "row"], ["dx"])
    add("Abs", ["dy"], ["ady"])
    add("Abs", ["dx"], ["adx"])
    add("Less", ["ady", "half"], ["Syb"])
    add("Less", ["adx", "half"], ["Sxb"])
    add("Cast", ["Syb"], ["Sy"], to=TensorProto.FLOAT)
    add("Cast", ["Sxb"], ["Sx"], to=TensorProto.FLOAT)
    add("MatMul", ["Sy", "rec"], ["sh1"])
    add("Transpose", ["Sx"], ["SxT"], perm=[1, 0])
    add("MatMul", ["sh1", "SxT"], ["val0"])   # (30,30)
    add("Unsqueeze", ["val0"], ["val"], axes=[0, 1])  # (1,1,30,30)
    # one-hot: relu(1-(kv4-val)^2) >0
    add("Sub", ["kv4", "val"], ["d4"])        # (1,10,30,30)
    add("Mul", ["d4", "d4"], ["d4s"])
    add("Greater", ["d4s", "half"], ["far"])  # far if differs by >=1 -> not this color
    add("Not", ["far"], ["output"])           # bool one-hot

    # R symmetric so RxT == Rx
    init3 = init2 + [
        numpy_helper.from_array(np.array(30.0, np.float32), "c30"),
        numpy_helper.from_array(np.arange(N, dtype=np.float32), "colv"),
        numpy_helper.from_array(np.array([N], np.int64), "ax1"),  # unused name guard
    ]
    # Slice index initializers
    for v in range(0, N + 1):
        init3.append(numpy_helper.from_array(np.array([v], np.int64), f"s{v}"))
        init3.append(numpy_helper.from_array(np.array([v], np.int64), f"e{v}"))
    init3 += [
        numpy_helper.from_array(np.array([1], np.int64), "ax1b"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0b"),
        numpy_helper.from_array(np.array([30, 1], np.int64), "sh301"),
    ]
    # fix slice axis names: I used 'ax1','ax0'
    init3 += [
        numpy_helper.from_array(np.array([1], np.int64), "ax1x"),
    ]
    raise SystemExit("placeholder")
