#!/usr/bin/env python3
"""Task 124 minimal rebuild: vertical diagonal-translation pattern continuation.

Rule (verified 267/267 in numpy): single-color input grid (H rows in 5..8, 10
cols) is a diagonally-repeating line/zigzag pattern.  Output is 10x10: the input
copied into its top H rows, then the rows below filled by continuing the input's
own minimal translational symmetry (p rows down, q cols right).  Equivalent:
output = max over k>=0 of (colored mask shifted down k*p, right k*q).  The minimal
(p,q) present across all examples is one of:
  (1,0),(1,1),(2,0),(2,1),(2,2),(3,0)   (priority = smallest p, then |q|).

Detection without H: a translation (p,q) is *valid* iff for every pair of REAL
input cells (r,c),(r-p,c-q) (present mask P = sum over channels) the colored masks
agree: sum P[r,c]*P[r-p,c-q]*(Mcol xor Mcol_shift) == 0.  Selector picks first
valid in priority order: sel_i = v_i * prod_{j<i}(1-v_j).

Single-channel propagation: propagate the colored mask Mcol (=P-X0) once with the
selected (p,q), then route to the color channel via per-channel presence
colpres (1,10,1,1).  Channel 0 (background) = 1 - propagated colored mask inside
the 10x10 grid.  Output is Greater(.,0) -> bool (free output tensor).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task124.onnx"
TASK = 124

# minimal candidate set (period-1 patterns are also period-2 with same
# continuation, so (1,0)/(1,1) are subsumed by (2,0)/(2,2)).  Verified 267/267.
CANDS = [(2, 0), (2, 1), (2, 2), (3, 0)]
DOUBLES = (1, 2)  # covers k = 0..3 (enough: max appended rows 5, min p 2)


KDIL = 4  # dilation covers k = 0..3


def conv_dilate_np(M, p, q):
    Kp = (KDIL - 1) * p + 1
    Kq = (KDIL - 1) * q + 1
    Mp = np.zeros((10 + Kp - 1, 10 + Kq - 1))
    Mp[Kp - 1:, Kq - 1:] = M
    ker = np.zeros((Kp, Kq))
    for k in range(KDIL):
        ker[(Kp - 1) - k * p, (Kq - 1) - k * q] = 1.0
    out = np.zeros((10, 10))
    for r in range(10):
        for c in range(10):
            out[r, c] = (ker * Mp[r:r + Kp, c:c + Kq]).sum()
    return out


def shift2d_np(M, dp, dq):
    R, C = M.shape[-2:]
    out = np.zeros_like(M)
    rs0, rs1 = max(0, dp), min(R, R + dp)
    cs0, cs1 = max(0, dq), min(C, C + dq)
    if rs1 <= rs0 or cs1 <= cs0:
        return out
    out[..., rs0:rs1, cs0:cs1] = M[..., rs0 - dp:rs1 - dp, cs0 - dq:cs1 - dq]
    return out


def numpy_pipeline(X):
    X10 = X[:, :10, :10]
    P = X10.sum(0)
    Mcol = P - X10[0]
    # validity: candidate valid iff its dilation introduces no new cell on the
    # always-real input rows [0:5]:  sum(dil * (1-Mcol) over rows[0:5]) == 0
    omm = 1.0 - Mcol
    vs = []
    for (p, q) in CANDS:
        dil = conv_dilate_np(Mcol, p, q)
        vs.append(1 if (dil[0:5] * omm[0:5]).sum() <= 0 else 0)
    sel, prod = [], 1
    for v in vs:
        sel.append(v * prod)
        prod *= (1 - v)
    acc = np.zeros((10, 10))
    for i, (p, q) in enumerate(CANDS):
        if sel[i]:
            acc = acc + conv_dilate_np(Mcol, p, q)
    # assembly: Mval = presence*color ; Equal(pad(Mval,255), [0..9]) -> one-hot
    cp = X.reshape(10, -1).max(1)          # ReduceMax per channel (full spatial)
    colsc = (cp * np.arange(10)).sum()     # the single grid color (1..9)
    accb = np.clip(acc, 0, 1)
    Mval = accb * colsc
    Mval30 = np.full((30, 30), 255.0)
    Mval30[:10, :10] = Mval
    out = np.zeros((10, 30, 30), bool)
    for c in range(10):
        out[c] = (Mval30 == c)
    return out


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task124.json"))
    sys.path.insert(0, f"{ROOT}/data/raw/neurogolf-2026/neurogolf_utils")
    import neurogolf_utils as U
    bad = tot = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            b = U.convert_to_numpy(ex)
            if not b:
                continue
            tot += 1
            if not np.array_equal(numpy_pipeline(b["input"][0]),
                                  b["output"][0] > 0.0):
                bad += 1
    print(f"numpy pipeline: {bad} wrong of {tot}")
    return bad == 0


def build():
    init = []
    seen = set()

    def add(arr, name):
        if name not in seen:
            init.append(numpy_helper.from_array(arr, name))
            seen.add(name)
        return name

    nodes = []
    F = TensorProto.FLOAT16  # working dtype (uint8 unsupported by ReduceSum)
    f16 = np.float16

    add(np.array([1], np.int64), "c0a")
    # region slice [.,.,0:10,0:10] on a (1,1,30,30) tensor
    add(np.array([0, 0], np.int64), "rg_s")
    add(np.array([10, 10], np.int64), "rg_e")
    add(np.array([2, 3], np.int64), "rg_a")

    # colored mask Mcol = sum over channels 1..9 (Conv with [0,1..1] kernel),
    # then crop to 10x10 region.
    add(np.array([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1), "Kcol")
    nodes.append(helper.make_node("Conv", ["input", "Kcol"], ["Mc30"],
                 kernel_shape=[1, 1]))                       # (1,1,30,30) f32
    nodes.append(helper.make_node("Slice",
                 ["Mc30", "rg_s", "rg_e", "rg_a"], ["Mcolf"]))  # (1,1,10,10) f32
    nodes.append(helper.make_node("Cast", ["Mcolf"], ["Mcol"], to=F))

    add(np.array(0, f16), "u0")
    add(np.array(1, f16), "u1")
    # row-slice [p:5] helper consts
    add(np.array([5], np.int64), "r5")
    add(np.array([2], np.int64), "ra2")

    def conv_kernel(p, q):
        """One Conv per candidate: dilation = sum_{k=0..3} Mcol[r-kp, c-kq].
        Kernel size (Kp,Kq), pads [Kp-1, Kq-1, 0, 0] keep 10x10."""
        Kp = (KDIL - 1) * p + 1
        Kq = (KDIL - 1) * q + 1
        W = np.zeros((1, 1, Kp, Kq), f16)
        for k in range(KDIL):
            W[0, 0, (Kp - 1) - k * p, (Kq - 1) - k * q] = 1.0
        return W, [Kp - 1, Kq - 1, 0, 0]

    # omm = 1 - Mcol (cells that are NOT colored) restricted later to rows [0:5]
    nodes.append(helper.make_node("Sub", ["u1", "Mcol"], ["omm"]))  # (1,1,10,10)
    add(np.array([5], np.int64), "row5e")
    add(np.array([0], np.int64), "row0s")
    add(np.array([2], np.int64), "rowax")
    nodes.append(helper.make_node("Slice",
                 ["omm", "row0s", "row5e", "rowax"], ["omm5"]))  # (1,1,5,10)

    # validity + propagation per candidate (priority selector)
    sel_names = []
    notprod = None
    dil_names = []
    for i, (p, q) in enumerate(CANDS):
        W, pads = conv_kernel(p, q)
        wn = add(W, f"K{i}")
        nodes.append(helper.make_node("Conv", ["Mcol", wn], [f"dil{i}"],
                     pads=pads, kernel_shape=list(W.shape[2:])))  # (1,1,10,10)
        dil_names.append(f"dil{i}")
        # validity: a candidate is valid iff its dilation introduces NO new cell
        # on the always-real input rows [0:5]:  sum(dil*omm over rows[0:5]) == 0.
        nodes.append(helper.make_node("Slice",
                     [f"dil{i}", "row0s", "row5e", "rowax"], [f"d5_{i}"]))
        nodes.append(helper.make_node("Mul", [f"d5_{i}", "omm5"], [f"prod{i}"]))
        nodes.append(helper.make_node("ReduceSum", [f"prod{i}"], [f"sc{i}"],
                     keepdims=0))
        nodes.append(helper.make_node("Min", [f"sc{i}", "u1"], [f"scc{i}"]))
        nodes.append(helper.make_node("Sub", ["u1", f"scc{i}"], [f"v{i}"]))
        v = f"v{i}"
        if notprod is None:
            sel = v
        else:
            sel = f"sel{i}"
            nodes.append(helper.make_node("Mul", [v, notprod], [sel]))
        sel_names.append(sel)
        nodes.append(helper.make_node("Sub", ["u1", v], [f"omv{i}"]))
        if notprod is None:
            notprod = f"omv{i}"
        else:
            nodes.append(helper.make_node("Mul", [notprod, f"omv{i}"], [f"np{i}"]))
            notprod = f"np{i}"

    # acc = sum_i sel_i * dil_i
    acc_terms = []
    for i in range(len(CANDS)):
        nodes.append(helper.make_node("Mul", [dil_names[i], sel_names[i]],
                     [f"wp{i}"]))
        acc_terms.append(f"wp{i}")
    nodes.append(helper.make_node("Sum", acc_terms, ["acc"]))  # (1,1,10,10)

    # the single grid color as a scalar: sum_c c * colpres_c  (color 1..9)
    nodes.append(helper.make_node("ReduceMax", ["input"], ["cpf"],
                 axes=[2, 3], keepdims=1))           # (1,10,1,1) f32
    nodes.append(helper.make_node("Cast", ["cpf"], ["cp"], to=F))
    add(np.arange(10, dtype=f16).reshape(1, 10, 1, 1), "rng")
    nodes.append(helper.make_node("Mul", ["cp", "rng"], ["cpr"]))   # (1,10,1,1)
    nodes.append(helper.make_node("ReduceSum", ["cpr"], ["colsc"],
                 keepdims=1))                                       # (1,1,1,1)
    # Mval = clip(acc,0,1) * color  -> color where colored, 0 where background
    nodes.append(helper.make_node("Min", ["acc", "u1"], ["accb"]))  # (1,1,10,10)
    nodes.append(helper.make_node("Mul", ["accb", "colsc"], ["Mvalf"]))  # f16
    nodes.append(helper.make_node("Cast", ["Mvalf"], ["Mval"],
                 to=TensorProto.UINT8))                            # (1,1,10,10) u8
    # Pad to 30x30 with sentinel 255 so pad cells match no channel (incl ch0).
    add(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "opad")
    add(np.array(255, np.uint8), "sent")
    nodes.append(helper.make_node("Pad", ["Mval", "opad", "sent"], ["Mval30"]))
    # output[c] = (Mval30 == c)  -> bool (1,10,30,30) = FREE graph output
    add(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng2")
    nodes.append(helper.make_node("Equal", ["Mval30", "rng2"], ["output"]))

    graph = helper.make_graph(
        nodes, "t124_continue",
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


def main():
    assert verify_numpy(), "numpy pipeline failed"
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"score_model: wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")


if __name__ == "__main__":
    main()
