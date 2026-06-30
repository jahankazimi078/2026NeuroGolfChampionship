#!/usr/bin/env python3
"""Task 379 minimal rebuild (family=connect).

Rule (verified 266/266 in numpy):
  Input has full 8-lines (entire rows OR entire columns of 8; the two orientations
  never appear together) plus isolated 2-pixels.  Each 2-pixel shoots a 2-coloured
  trail perpendicular to the NEAREST 8-line on each reachable side (above/below for
  horizontal lines, left/right for vertical lines).  Where a trail meets a line a
  3x3 ring of 8s is drawn with the crossing cell set to 2.  The trail fills the
  cells between the 2-pixel and the ring, stopping one cell short of the ring
  (i.e. at R-2 / R+2 where R is the line row; the ring occupies R-1..R+1).

Graph (opset 12, ir 8).  All work is done in a 20x20 frame (max grid is 20x20,
lines never touch a grid edge), tensors are fp16 (cumulative MaxPools) and bool.
Cumulative-max ("nearest event above/below within a band, blocked by lines") is
done with a single MaxPool of kernel (20,1) and one-sided padding -- this is the
cheap replacement for an unrolled cummax.  Directional shifts use MatMul with
shifted-identity 20x20 consts.  Two orientations are handled by running the same
"hpass" sub-computation on the grid and on its transpose.

  per orientation (rows axis = the line-normal axis):
    f2d = cummax_down(two * rampD)   fLd = cummax_down(line * rampD)   (event ABOVE)
    f2u = cummax_up  (two * rampU)   fLu = cummax_up  (line * rampU)   (event BELOW)
       rampD = 1..20 (so cummax keeps the closest event above),
       rampU = 20..1 (so cummax keeps the closest event below).
    tsd = f2d > fLd  (a 2 lies above i within the band)   tsu = f2u > fLu
    line_below = cummax_up(shift_up(line))     line_above = cummax_down(shift_dn(line))
    down = tsd & line_below & ~line(i+1) & ~line
    up   = tsu & line_above & ~line(i-1) & ~line
    ringcenter = line & ( tsd(i-1) | tsu(i+1) )
    ring = MaxPool3x3(ringcenter)
    two_out = down | up | ringcenter ;  eight_out = ring & ~ringcenter
  Final: eight = ringsH | ringsV | original-8-lines ; paint uint8 colour grid M
  (255 outside present grid, else 0/2/8), Pad to 30x30 with 255, Equal vs [0..9]
  -> (1,10,30,30) bool output (the output tensor is FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task379.onnx"
TASK = 379
N = 20

RAMP_D = (np.arange(N) + 1).astype(np.uint8).reshape(1, 1, N, 1)   # 1..20
RAMP_U = (N - np.arange(N)).astype(np.uint8).reshape(1, 1, N, 1)   # 20..1
SDN = np.eye(N, k=-1, dtype=np.float16)   # (SDN @ x)[i] = x[i-1]
SUP = np.eye(N, k=1, dtype=np.float16)    # (SUP @ x)[i] = x[i+1]


def f16c(arr, name):
    return numpy_helper.from_array(arr.astype(np.float16), name)


def build():
    nodes = []
    init = [
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "two_st"),
        numpy_helper.from_array(np.array([3, N, N], np.int64), "two_en"),
        numpy_helper.from_array(np.array([8, 0, 0], np.int64), "eig_st"),
        numpy_helper.from_array(np.array([9, N, N], np.int64), "eig_en"),
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "bg_st"),
        numpy_helper.from_array(np.array([1, N, N], np.int64), "bg_en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax123"),
        numpy_helper.from_array(RAMP_D, "rampD"),
        numpy_helper.from_array(RAMP_U, "rampU"),
        f16c(SDN, "SDN"), f16c(SUP, "SUP"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half32"),
        numpy_helper.from_array(np.array(2.5, np.float32), "two5_32"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(2, np.uint8), "c2"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(0, np.uint8), "c0"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N],
                                         np.int64), "pads"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1),
                                "rng"),
    ]

    # ---- extract two / eight / bg / present at (1,1,20,20), all fp32 ----
    # colours present are only {0,2,8}; present = ch0 + ch2 + ch8 (avoids a 30x30 reduce).
    nodes += [
        helper.make_node("Slice", ["input", "two_st", "two_en", "ax123"], ["two_f"]),
        helper.make_node("Slice", ["input", "eig_st", "eig_en", "ax123"], ["eig_f"]),
        helper.make_node("Slice", ["input", "bg_st", "bg_en", "ax123"], ["bg_f"]),
        helper.make_node("Sum", ["two_f", "eig_f", "bg_f"], ["pres_f"]),
        helper.make_node("Greater", ["two_f", "half32"], ["two_b"]),
        helper.make_node("Greater", ["pres_f", "half32"], ["presb"]),
        helper.make_node("Greater", ["eig_f", "half32"], ["eigb"]),
    ]

    def cummax(src, up, name):
        # MaxPool kernel (N,1); pad top by N-1 -> cummax over rows<=i (down);
        # pad bottom -> cummax over rows>=i (up).
        pads = [0, 0, N - 1, 0] if up else [N - 1, 0, 0, 0]
        nodes.append(helper.make_node("MaxPool", [src], [name],
                                      kernel_shape=[N, 1], pads=pads, strides=[1, 1]))
        return name

    def hpass(two_b, line_b, p):
        # two_b, line_b : (1,1,20,20) bool.  rows axis (dim2) is the line-normal axis.
        nonlocal nodes
        # ramp-encode 2s / lines as uint8 via Where, then cummax (MaxPool, uint8).
        nodes += [
            helper.make_node("Where", [two_b, "rampD", "u0"], [f"t2d{p}"]),
            helper.make_node("Where", [line_b, "rampD", "u0"], [f"tLd{p}"]),
            helper.make_node("Where", [two_b, "rampU", "u0"], [f"t2u{p}"]),
            helper.make_node("Where", [line_b, "rampU", "u0"], [f"tLu{p}"]),
        ]
        cummax(f"t2d{p}", False, f"f2d{p}")   # nearest 2 ABOVE  (uint8)
        cummax(f"tLd{p}", False, f"fLd{p}")   # nearest line ABOVE
        cummax(f"t2u{p}", True, f"f2u{p}")    # nearest 2 BELOW
        cummax(f"tLu{p}", True, f"fLu{p}")    # nearest line BELOW
        nodes += [
            # tsd/tsu: a 2 lies above/below i within the band (line cells are excluded
            # automatically: at a line, the line's own ramp value dominates fLd/fLu).
            helper.make_node("Greater", [f"f2d{p}", f"fLd{p}"], [f"tsd{p}"]),  # bool
            helper.make_node("Greater", [f"f2u{p}", f"fLu{p}"], [f"tsu{p}"]),
            # line existence on each side (reuse fLd/fLu, uint8)
            helper.make_node("Greater", [f"fLd{p}", "u0"], [f"labv{p}"]),
            helper.make_node("Greater", [f"fLu{p}", "u0"], [f"lbel{p}"]),
            # raw trail = (2 above & line below) | (2 below & line above)
            helper.make_node("And", [f"tsd{p}", f"lbel{p}"], [f"down{p}"]),
            helper.make_node("And", [f"tsu{p}", f"labv{p}"], [f"up{p}"]),
            helper.make_node("Or", [f"down{p}", f"up{p}"], [f"tr0{p}"]),
            # ringcenter = line & (tsd(i-1) | tsu(i+1)) via fp16 shifts
            helper.make_node("Cast", [f"tsd{p}"], [f"tsdf{p}"], to=TensorProto.FLOAT16),
            helper.make_node("Cast", [f"tsu{p}"], [f"tsuf{p}"], to=TensorProto.FLOAT16),
            helper.make_node("MatMul", ["SDN", f"tsdf{p}"], [f"ra{p}"]),  # tsd(i-1)
            helper.make_node("MatMul", ["SUP", f"tsuf{p}"], [f"rb{p}"]),  # tsu(i+1)
            helper.make_node("Greater", [f"ra{p}", "half"], [f"rab{p}"]),
            helper.make_node("Greater", [f"rb{p}", "half"], [f"rbb{p}"]),
            helper.make_node("Or", [f"rab{p}", f"rbb{p}"], [f"ror{p}"]),
            helper.make_node("And", [line_b, f"ror{p}"], [f"rc{p}"]),  # ringcenter bool
            # ring = 3x3 maxpool(ringcenter); uint8 marker so >0 == in ring
            helper.make_node("Where", [f"rc{p}", "rampD", "u0"], [f"rcu{p}"]),
            helper.make_node("MaxPool", [f"rcu{p}"], [f"ringu{p}"],
                             kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
            helper.make_node("Greater", [f"ringu{p}", "u0"], [f"ringb{p}"]),
        ]
        # return raw trail, ring, ringcenter; ring-removal & merge done once in combine
        return f"tr0{p}", f"ringb{p}", f"rc{p}"

    # ---- horizontal-line detection (full 8 rows): row8==rowp & row8>2.5 ----
    nodes += [
        helper.make_node("ReduceSum", ["eig_f"], ["row8"], axes=[3], keepdims=1),
        helper.make_node("ReduceSum", ["pres_f"], ["rowp"], axes=[3], keepdims=1),
        helper.make_node("Equal", ["row8", "rowp"], ["heq"]),
        helper.make_node("Greater", ["row8", "two5_32"], ["hbig"]),
        helper.make_node("And", ["heq", "hbig"], ["hl_row"]),       # (1,1,N,1) bool
        helper.make_node("And", ["hl_row", "presb"], ["lineH"]),    # (1,1,N,N) bool
        # vertical-line detection (full 8 cols)
        helper.make_node("ReduceSum", ["eig_f"], ["col8"], axes=[2], keepdims=1),
        helper.make_node("ReduceSum", ["pres_f"], ["colp"], axes=[2], keepdims=1),
        helper.make_node("Equal", ["col8", "colp"], ["veq"]),
        helper.make_node("Greater", ["col8", "two5_32"], ["vbig"]),
        helper.make_node("And", ["veq", "vbig"], ["vl_col"]),       # (1,1,1,N) bool
        helper.make_node("And", ["vl_col", "presb"], ["lineV"]),
        # transpose two_b and lineV so columns become the rows axis
        helper.make_node("Transpose", ["two_b"], ["twoT"], perm=[0, 1, 3, 2]),
        helper.make_node("Transpose", ["lineV"], ["lineVT"], perm=[0, 1, 3, 2]),
    ]

    tr0H, ringH, rcH = hpass("two_b", "lineH", "H")
    tr0VT, ringVT, rcVT = hpass("twoT", "lineVT", "V")
    nodes += [
        helper.make_node("Transpose", [tr0VT], ["tr0Vu"], perm=[0, 1, 3, 2]),
        helper.make_node("Transpose", [ringVT], ["ringVu"], perm=[0, 1, 3, 2]),
        helper.make_node("Transpose", [rcVT], ["rcVu"], perm=[0, 1, 3, 2]),
        # merge orientations
        helper.make_node("Or", [tr0H, "tr0Vu"], ["tr0_all"]),
        helper.make_node("Or", [ringH, "ringVu"], ["ring_all"]),
        helper.make_node("Or", [rcH, "rcVu"], ["rc_all"]),
        # trail keeps only cells not covered by a ring (ring stays 8 at R-1..R+1)
        helper.make_node("Not", ["ring_all"], ["nring_all"]),
        helper.make_node("And", ["tr0_all", "nring_all"], ["trail"]),
        helper.make_node("Or", ["trail", "rc_all"], ["two_all"]),
        helper.make_node("Or", ["ring_all", "eigb"], ["eig_all"]),
        helper.make_node("And", ["two_all", "presb"], ["two_in"]),
        helper.make_node("And", ["eig_all", "presb"], ["eig_in"]),
        # paint colour grid M (uint8): 255 outside, 0 bg, 8 rings/lines, 2 trails/centres
        helper.make_node("Where", ["presb", "c0", "sent"], ["M0"]),
        helper.make_node("Where", ["eig_in", "c8", "M0"], ["M1"]),
        helper.make_node("Where", ["two_in", "c2", "M1"], ["M2"]),     # (1,1,20,20)
        helper.make_node("Pad", ["M2", "pads", "sent"], ["Mp"]),       # (1,1,30,30)
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),          # (1,10,30,30)
    ]

    graph = helper.make_graph(
        nodes, "t379_connect",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
