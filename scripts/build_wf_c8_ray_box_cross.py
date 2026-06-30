#!/usr/bin/env python3
"""Ray-and-box crossing template (task379, cluster c8).

Rule family: the grid holds several full-length 8-lines (either all full rows
or all full columns) and a few 2-dots. Each 2-dot shoots a 2-ray perpendicular
to the lines, in each direction that actually contains an 8-line, stopping at
(and including) the nearest line. At every line the ray crosses, a 3x3 box is
stamped: 8 border, 2 center. Lines stay 8 elsewhere. Colors are {0,2,8}, bg 0.

Implementation (opset 10): masks computed with constant triangular matrices
(prefix/suffix scans via MatMul) and the one-hot/step tricks. Both orientations
(row-lines and column-lines) are computed and selected by an orientation flag.
The 3x3 box border is a ones-kernel Conv (dilation) minus the centers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
RAW_DIR = ROOT / "data" / "raw" / "neurogolf-2026"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

CHANNELS, HEIGHT, WIDTH = 10, 30, 30


def load_examples(task_num: int) -> dict:
    with open(RAW_DIR / f"task{task_num:03d}.json") as f:
        return json.load(f)


@dataclass
class Result:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def _dil3(M: np.ndarray) -> np.ndarray:
    H, W = M.shape
    out = M.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            s = np.zeros_like(M)
            r0, r1 = max(0, dr), min(H, H + dr)
            c0, c1 = max(0, dc), min(W, W + dc)
            s[r0:r1, c0:c1] = M[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
            out |= s
    return out


def predict(grid: np.ndarray) -> np.ndarray | None:
    if not set(int(v) for v in np.unique(grid)).issubset({0, 2, 8}):
        return None
    H, W = grid.shape
    m8 = (grid == 8)
    dot = (grid == 2)
    horiz = (m8.sum(1) >= W).any()
    vert = (m8.sum(0) >= H).any()
    if horiz == vert:
        return None
    C = np.zeros((H, W), bool)
    rayfill = np.zeros((H, W), bool)
    if horiz:
        lines = np.where(m8.sum(1) >= W)[0]
        if lines.size == 0:
            return None
        for c in range(W):
            col = np.where(dot[:, c])[0]
            if col.size == 0:
                continue
            dd = col[0]
            up = [L for L in lines if L < dd]
            down = [L for L in lines if L > dd]
            tg = ([max(up)] if up else []) + ([min(down)] if down else [])
            for L in tg:
                lo, hi = min(dd, L), max(dd, L)
                rayfill[lo:hi + 1, c] = True
                C[L, c] = True
        orig = np.zeros((H, W), bool)
        orig[m8.sum(1) >= W, :] = True
    else:
        lines = np.where(m8.sum(0) >= H)[0]
        if lines.size == 0:
            return None
        for r in range(H):
            row = np.where(dot[r])[0]
            if row.size == 0:
                continue
            dd = row[0]
            left = [L for L in lines if L < dd]
            right = [L for L in lines if L > dd]
            tg = ([max(left)] if left else []) + ([min(right)] if right else [])
            for L in tg:
                lo, hi = min(dd, L), max(dd, L)
                rayfill[r, lo:hi + 1] = True
                C[r, L] = True
        orig = np.zeros((H, W), bool)
        orig[:, m8.sum(0) >= H] = True
    border = _dil3(C) & ~C
    two = (dot | rayfill | C) & ~border
    eight = (orig | border) & ~two
    out = np.zeros((H, W), int)
    out[eight] = 8
    out[two] = 2
    return out


# ---------------- ONNX graph ----------------

def build_graph() -> onnx.ModelProto:
    idx = np.arange(HEIGHT)
    LTeq = (idx[:, None] >= idx[None, :]).astype(np.float32)       # (30,30) b<=a
    UTeq = (idx[:, None] <= idx[None, :]).astype(np.float32)       # b>=a
    LTstrict = (idx[:, None] > idx[None, :]).astype(np.float32)    # b<a (count strictly above)
    UTstrict = (idx[:, None] < idx[None, :]).astype(np.float32)    # b>a (count strictly below)
    ones_kernel = np.ones((1, 1, 3, 3), dtype=np.float32)

    inits = [
        numpy_helper.from_array(LTeq, name="LTeq"),
        numpy_helper.from_array(UTeq, name="UTeq"),
        numpy_helper.from_array(LTstrict, name="LTstrict"),
        numpy_helper.from_array(UTstrict, name="UTstrict"),
        numpy_helper.from_array(ones_kernel, name="ones_k"),
        numpy_helper.from_array(np.asarray(1.0, np.float32), name="one"),
        numpy_helper.from_array(np.asarray(0.5, np.float32), name="half"),
        numpy_helper.from_array(np.asarray(1000.0, np.float32), name="big"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="idx2"),
        numpy_helper.from_array(np.array([8], dtype=np.int64), name="idx8"),
    ]

    n = []
    A = helper.make_node

    # channel masks
    n.append(A("Gather", ["input", "idx2"], ["D"], axis=1))    # (1,1,30,30) dots
    n.append(A("Gather", ["input", "idx8"], ["M8"], axis=1))   # 8 cells
    n.append(A("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1))

    # active height/width
    n.append(A("ReduceSum", ["present"], ["rowpres_raw"], axes=[3], keepdims=1))  # (1,1,30,1)
    n.append(A("Clip", ["rowpres_raw"], ["rowpres"], min=0.0, max=1.0))
    n.append(A("ReduceSum", ["rowpres"], ["Ha"], axes=[2], keepdims=1))           # (1,1,1,1)
    n.append(A("ReduceSum", ["present"], ["colpres_raw"], axes=[2], keepdims=1))  # (1,1,1,30)
    n.append(A("Clip", ["colpres_raw"], ["colpres"], min=0.0, max=1.0))
    n.append(A("ReduceSum", ["colpres"], ["Wa"], axes=[3], keepdims=1))

    # ---------------- HORIZONTAL branch (row lines) ----------------
    # rowsum8 (1,1,30,1); full row if rowsum8>=Wa
    n.append(A("ReduceSum", ["M8"], ["rowsum8"], axes=[3], keepdims=1))           # (1,1,30,1)
    n.append(A("Sub", ["rowsum8", "Wa"], ["rs_minus_wa"]))
    n.append(A("Add", ["rs_minus_wa", "one"], ["rs1"]))
    n.append(A("Clip", ["rs1"], ["Lr"], min=0.0, max=1.0))                        # (1,1,30,1) line row indicator
    # Lm (broadcast over cols): multiply Lr by ones via colpres? just broadcast with Add 0
    n.append(A("Mul", ["Lr", "present"], ["Lm_tmp"]))   # present is 1 in active grid -> (1,1,30,30)? present(1,1,30,30)*Lr(1,1,30,1) broadcasts
    # Lm should be 1 wherever row is a line AND cell active
    n.append(A("Clip", ["Lm_tmp"], ["Lm"], min=0.0, max=1.0))

    # prefix/suffix line counts via matmul along rows: need (30,30)@(1,1,30,1)
    # MatMul(LTstrict, Lr): LTstrict (30,30) broadcast with (1,1,30,1)?  use 4D: make LTstrict (1,1,30,30)
    # We'll reshape const matrices to (1,1,30,30) by adding batch dims via Unsqueeze-free: they are 2D inits.
    # MatMul of (30,30) and (1,1,30,1) -> broadcasting: treat as batched. ORT supports.
    n.append(A("MatMul", ["LTstrict", "Lr"], ["prefixL"]))   # (1,1,30,1)
    n.append(A("MatMul", ["UTstrict", "Lr"], ["suffixL"]))   # (1,1,30,1)
    # DA = clip(LTeq @ D) ; DB = clip(UTeq @ D)
    n.append(A("MatMul", ["LTeq", "D"], ["DA_raw"]))         # (1,1,30,30)
    n.append(A("Clip", ["DA_raw"], ["DA"], min=0.0, max=1.0))
    n.append(A("MatMul", ["UTeq", "D"], ["DB_raw"]))
    n.append(A("Clip", ["DB_raw"], ["DB"], min=0.0, max=1.0))
    # prefixL_at_dot per col = sum_r D * prefixL  (prefixL broadcast over cols)
    n.append(A("Mul", ["D", "prefixL"], ["D_pref"]))        # (1,1,30,30)
    n.append(A("ReduceSum", ["D_pref"], ["prefAtDot"], axes=[2], keepdims=1))  # (1,1,1,30)
    n.append(A("Mul", ["D", "suffixL"], ["D_suf"]))
    n.append(A("ReduceSum", ["D_suf"], ["sufAtDot"], axes=[2], keepdims=1))    # (1,1,1,30)
    # gates
    n.append(A("Clip", ["sufAtDot"], ["gate_down"], min=0.0, max=1.0))
    n.append(A("Clip", ["prefAtDot"], ["gate_up"], min=0.0, max=1.0))
    # eqdown = (prefixL == prefAtDot) via one-hot trick relu(1-(diff)^2) (integer-valued)
    n.append(A("Sub", ["prefixL", "prefAtDot"], ["dd_down"]))   # (1,1,30,30) broadcast
    n.append(A("Mul", ["dd_down", "dd_down"], ["dd_down2"]))
    n.append(A("Sub", ["one", "dd_down2"], ["eqd_raw"]))
    n.append(A("Relu", ["eqd_raw"], ["eqdown"]))
    n.append(A("Sub", ["suffixL", "sufAtDot"], ["dd_up"]))
    n.append(A("Mul", ["dd_up", "dd_up"], ["dd_up2"]))
    n.append(A("Sub", ["one", "dd_up2"], ["equ_raw"]))
    n.append(A("Relu", ["equ_raw"], ["equp"]))
    # downray = DA*eqdown*gate_down ; upray = DB*equp*gate_up
    n.append(A("Mul", ["DA", "eqdown"], ["dr_a"]))
    n.append(A("Mul", ["dr_a", "gate_down"], ["downray"]))
    n.append(A("Mul", ["DB", "equp"], ["ur_a"]))
    n.append(A("Mul", ["ur_a", "gate_up"], ["upray"]))
    n.append(A("Add", ["downray", "upray"], ["ray_h_raw"]))
    n.append(A("Clip", ["ray_h_raw"], ["ray_h"], min=0.0, max=1.0))
    # C_h = Lm * ray_h
    n.append(A("Mul", ["Lm", "ray_h"], ["C_h"]))
    # border_h = clip(Conv(C_h, ones3x3, pad1)) - C_h, relu
    n.append(A("Conv", ["C_h", "ones_k"], ["Cdil_h_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    n.append(A("Clip", ["Cdil_h_raw"], ["Cdil_h"], min=0.0, max=1.0))
    n.append(A("Sub", ["Cdil_h", "C_h"], ["border_h_raw"]))
    n.append(A("Relu", ["border_h_raw"], ["border_h"]))
    # two_h = (D | ray_h | C_h) & ~border_h ; eight_h = (Lm | border_h) & ~two_h
    n.append(A("Add", ["D", "ray_h"], ["t_h_a"]))
    n.append(A("Add", ["t_h_a", "C_h"], ["t_h_b"]))
    n.append(A("Clip", ["t_h_b"], ["t_h_or"], min=0.0, max=1.0))
    n.append(A("Sub", ["t_h_or", "border_h"], ["two_h_raw"]))
    n.append(A("Relu", ["two_h_raw"], ["two_h"]))
    n.append(A("Add", ["Lm", "border_h"], ["e_h_a"]))
    n.append(A("Clip", ["e_h_a", ], ["e_h_or"], min=0.0, max=1.0))
    n.append(A("Sub", ["e_h_or", "two_h"], ["eight_h_raw"]))
    n.append(A("Relu", ["eight_h_raw"], ["eight_h"]))

    # ---------------- VERTICAL branch (col lines) ----------------
    n.append(A("ReduceSum", ["M8"], ["colsum8"], axes=[2], keepdims=1))           # (1,1,1,30)
    n.append(A("Sub", ["colsum8", "Ha"], ["cs_minus_ha"]))
    n.append(A("Add", ["cs_minus_ha", "one"], ["cs1"]))
    n.append(A("Clip", ["cs1"], ["Lc"], min=0.0, max=1.0))                        # (1,1,1,30)
    n.append(A("Mul", ["Lc", "present"], ["Lmv_tmp"]))
    n.append(A("Clip", ["Lmv_tmp"], ["Lmv"], min=0.0, max=1.0))
    # prefix/suffix along cols: MatMul(Lc, LTstrict) where Lc (1,1,1,30) @ (30,30) -> (1,1,1,30)
    # prefixL_left[c] = #line cols strictly left = sum_{b<c} Lc[b]; use Lc @ (LTstrict^T)?  define via matmul Lc(1,1,1,30) x A(30,30)
    # We want out[c] = sum_b Lc[b]*Amat[b,c]. With Amat[b,c]=1 if b<c (strictly left). That's UTstrict (b<a? ) -> need [b,c] with b<c => entry (b,c). UTstrict[i,j]=1 if j>i i.e. i<j => UTstrict[b,c]=1 if c>b. Good = strictly-left count.
    n.append(A("MatMul", ["Lc", "UTstrict"], ["prefLv"]))   # (1,1,1,30) lines strictly left
    n.append(A("MatMul", ["Lc", "LTstrict"], ["sufLv"]))    # lines strictly right (b>c)
    # DA_v[r,c] = dot at-or-left = sum_{b<=c} D[r,b] = D @ Amat with Amat[b,c]=1 if b<=c => UTeq[b,c]=1 if c>=b
    n.append(A("MatMul", ["D", "UTeq"], ["DAv_raw"]))
    n.append(A("Clip", ["DAv_raw"], ["DAv"], min=0.0, max=1.0))
    n.append(A("MatMul", ["D", "LTeq"], ["DBv_raw"]))       # dot at-or-right
    n.append(A("Clip", ["DBv_raw"], ["DBv"], min=0.0, max=1.0))
    # prefLv_at_dot per row = sum_c D * prefLv  (broadcast)
    n.append(A("Mul", ["D", "prefLv"], ["Dpv"]))
    n.append(A("ReduceSum", ["Dpv"], ["prefAtDotV"], axes=[3], keepdims=1))   # (1,1,30,1)
    n.append(A("Mul", ["D", "sufLv"], ["Dsv"]))
    n.append(A("ReduceSum", ["Dsv"], ["sufAtDotV"], axes=[3], keepdims=1))
    n.append(A("Clip", ["sufAtDotV"], ["gate_right"], min=0.0, max=1.0))
    n.append(A("Clip", ["prefAtDotV"], ["gate_left"], min=0.0, max=1.0))
    # rightray (down-analog): DAv (dot at-or-left), prefLv match, gate=line right of dot
    n.append(A("Sub", ["prefLv", "prefAtDotV"], ["dr_d"]))
    n.append(A("Mul", ["dr_d", "dr_d"], ["dr_d2"]))
    n.append(A("Sub", ["one", "dr_d2"], ["eqr_raw"]))
    n.append(A("Relu", ["eqr_raw"], ["eqright"]))
    # leftray (up-analog): DBv (dot at-or-right), sufLv match, gate=line left of dot
    n.append(A("Sub", ["sufLv", "sufAtDotV"], ["dl_d"]))
    n.append(A("Mul", ["dl_d", "dl_d"], ["dl_d2"]))
    n.append(A("Sub", ["one", "dl_d2"], ["eql_raw"]))
    n.append(A("Relu", ["eql_raw"], ["eqleft"]))
    n.append(A("Mul", ["DAv", "eqright"], ["rr_a"]))
    n.append(A("Mul", ["rr_a", "gate_right"], ["rightray"]))
    n.append(A("Mul", ["DBv", "eqleft"], ["lr_a"]))
    n.append(A("Mul", ["lr_a", "gate_left"], ["leftray"]))
    n.append(A("Add", ["leftray", "rightray"], ["ray_v_raw"]))
    n.append(A("Clip", ["ray_v_raw"], ["ray_v"], min=0.0, max=1.0))
    n.append(A("Mul", ["Lmv", "ray_v"], ["C_v"]))
    n.append(A("Conv", ["C_v", "ones_k"], ["Cdil_v_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    n.append(A("Clip", ["Cdil_v_raw"], ["Cdil_v"], min=0.0, max=1.0))
    n.append(A("Sub", ["Cdil_v", "C_v"], ["border_v_raw"]))
    n.append(A("Relu", ["border_v_raw"], ["border_v"]))
    n.append(A("Add", ["D", "ray_v"], ["t_v_a"]))
    n.append(A("Add", ["t_v_a", "C_v"], ["t_v_b"]))
    n.append(A("Clip", ["t_v_b"], ["t_v_or"], min=0.0, max=1.0))
    n.append(A("Sub", ["t_v_or", "border_v"], ["two_v_raw"]))
    n.append(A("Relu", ["two_v_raw"], ["two_v"]))
    n.append(A("Add", ["Lmv", "border_v"], ["e_v_a"]))
    n.append(A("Clip", ["e_v_a"], ["e_v_or"], min=0.0, max=1.0))
    n.append(A("Sub", ["e_v_or", "two_v"], ["eight_v_raw"]))
    n.append(A("Relu", ["eight_v_raw"], ["eight_v"]))

    # ---------------- orientation select ----------------
    # flag_h = 1 if any full row (ReduceMax Lr >0). Lr already encodes full rows.
    n.append(A("ReduceMax", ["Lr"], ["flag_h"], axes=[2], keepdims=1))  # (1,1,1,1) 0/1
    n.append(A("Sub", ["one", "flag_h"], ["flag_v"]))
    n.append(A("Mul", ["two_h", "flag_h"], ["two_h_s"]))
    n.append(A("Mul", ["two_v", "flag_v"], ["two_v_s"]))
    n.append(A("Add", ["two_h_s", "two_v_s"], ["two_all"]))
    n.append(A("Mul", ["eight_h", "flag_h"], ["eight_h_s"]))
    n.append(A("Mul", ["eight_v", "flag_v"], ["eight_v_s"]))
    n.append(A("Add", ["eight_h_s", "eight_v_s"], ["eight_all"]))
    # mask to active grid
    n.append(A("Mul", ["two_all", "present"], ["two_m"]))
    n.append(A("Mul", ["eight_all", "present"], ["eight_m"]))

    # ---------------- assemble one-hot ----------------
    n.append(A("Sub", ["present", "two_m"], ["ch0_a"]))
    n.append(A("Sub", ["ch0_a", "eight_m"], ["ch0_out"]))
    n.append(A("Sub", ["D", "D"], ["zero1"]))
    chans = ["ch0_out", "zero1", "two_m", "zero1", "zero1", "zero1",
             "zero1", "zero1", "eight_m", "zero1"]
    n.append(A("Concat", chans, ["output"], axis=1))

    graph = helper.make_graph(
        n, "ray_box_cross",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, CHANNELS, HEIGHT, WIDTH])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, CHANNELS, HEIGHT, WIDTH])],
        inits,
    )
    return helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: dict):
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize failed")
    opts = onnxruntime.SessionOptions()
    opts.enable_profiling = True
    opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.profile_file_prefix = "wf_c8_raybox"
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), opts)
    all_ex = examples["train"] + examples["test"] + examples["arc-gen"]
    right, wrong, _ = ng.verify_subset(session, all_ex)
    trace = session.end_profiling()
    memory, params = ng.score_network(sanitized, trace)
    pts = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return right, wrong, int(memory), int(params), float(pts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-ids", type=int, nargs="*", default=[379])
    ap.add_argument("--out-dir", type=str,
                    default=str(ROOT / "data" / "processed" / "wf_c8_ray_box_cross"))
    args = ap.parse_args()
    model_dir = Path(args.out_dir) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for t in args.task_ids:
        ex = load_examples(t)
        all_ex = ex["train"] + ex["test"] + ex["arc-gen"]
        bad = 0
        for e in all_ex:
            p = predict(np.array(e["input"]))
            if p is None or not np.array_equal(p, np.array(e["output"])):
                bad += 1
        if bad:
            results.append(Result(t, "skip", reason=f"numpy {bad} wrong"))
            print(f"task{t}: numpy precheck FAILED {bad}")
            continue
        model = build_graph()
        mp = model_dir / f"task{t:03d}.onnx"
        onnx.save(model, mp)
        right, wrong, mem, par, pts = verify_model(mp, ex)
        if wrong == 0:
            results.append(Result(t, "ok", len(all_ex), mem, par, pts, str(mp)))
            print(f"task{t}: OK right={right} wrong=0 mem={mem} params={par} pts={pts:.3f}")
        else:
            mp.unlink(missing_ok=True)
            results.append(Result(t, "fail", reason=f"onnx wrong={wrong}"))
            print(f"task{t}: ONNX wrong={wrong}")
    (Path(args.out_dir) / "metrics.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
