#!/usr/bin/env python3
"""Build an exact opset-10 bracket-growth model for NeuroGolf task 284.

Two colored dots sharing a row or column grow symmetric brackets.  The graph
computes orientation, endpoint coordinates/colors, the dynamic midpoint, stems,
five-cell perpendicular bars, and the two inward hooks entirely from input.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS))
import neurogolf_utils as U  # noqa: E402

TASK = 284
OUT_DIR = ROOT / "data" / "processed" / "wf2_brackets"
MODEL_PATH = OUT_DIR / "models" / f"task{TASK:03d}.onnx"


def init(name: str, value: np.ndarray | float) -> onnx.TensorProto:
    return numpy_helper.from_array(np.asarray(value, dtype=np.float32), name=name)


def make_model() -> onnx.ModelProto:
    inp = onnx.helper.make_tensor_value_info("input", U._DATA_TYPE, U._GRID_SHAPE)
    out = onnx.helper.make_tensor_value_info("output", U._DATA_TYPE, U._GRID_SHAPE)
    iota_r = np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1)
    iota_c = np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30)
    bg = np.zeros((1, 10, 1, 1), dtype=np.float32)
    bg[0, 0, 0, 0] = 1.0
    initializers = [
        init("iota_r", iota_r),
        init("iota_c", iota_c),
        init("one", 1.0),
        init("two", 2.0),
        init("big", 100.0),
        init("bg_chan", bg),
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="zero_idx"),
    ]
    n: list[onnx.NodeProto] = []

    def node(op: str, inputs: list[str], output: str, **attrs) -> str:
        n.append(onnx.helper.make_node(op, inputs, [output], **attrs))
        return output

    def add(a: str, b: str, o: str) -> str:
        return node("Add", [a, b], o)

    def sub(a: str, b: str, o: str) -> str:
        return node("Sub", [a, b], o)

    def mul(a: str, b: str, o: str) -> str:
        return node("Mul", [a, b], o)

    def clip(a: str, o: str) -> str:
        return node("Clip", [a], o, min=0.0, max=1.0)

    def onehot(axis: str, coord: str, prefix: str) -> str:
        d = sub(axis, coord, prefix + "_d")
        sq = mul(d, d, prefix + "_sq")
        raw = sub("one", sq, prefix + "_raw")
        return node("Relu", [raw], prefix)

    def inclusive(axis: str, lo: str, hi: str, prefix: str) -> str:
        ge0 = sub(axis, lo, prefix + "_ge0")
        ge1 = add(ge0, "one", prefix + "_ge1")
        ge = clip(ge1, prefix + "_ge")
        le0 = sub(hi, axis, prefix + "_le0")
        le1 = add(le0, "one", prefix + "_le1")
        le = clip(le1, prefix + "_le")
        return mul(ge, le, prefix)

    def union(parts: list[str], prefix: str) -> str:
        cur = parts[0]
        for k, part in enumerate(parts[1:], 1):
            cur = add(cur, part, f"{prefix}_a{k}")
        return clip(cur, prefix)

    present = node("ReduceSum", ["input"], "present", axes=[1], keepdims=1)
    bg_cells = node("Gather", ["input", "zero_idx"], "bg_cells", axis=1)
    marker = sub(present, bg_cells, "marker")
    rprof = node("ReduceSum", [marker], "rprof_raw", axes=[3], keepdims=1)
    cprof = node("ReduceSum", [marker], "cprof_raw", axes=[2], keepdims=1)
    rocc = clip(rprof, "rocc")
    cocc = clip(cprof, "cocc")

    rw = mul(rocc, "iota_r", "rw")
    rmax = node("ReduceMax", [rw], "rmax", axes=[2], keepdims=1)
    rinv = sub("one", rocc, "rinv")
    rpen = mul(rinv, "big", "rpen")
    rmasked = add(rw, rpen, "rmasked")
    rmin = node("ReduceMin", [rmasked], "rmin", axes=[2], keepdims=1)

    cw = mul(cocc, "iota_c", "cw")
    cmax = node("ReduceMax", [cw], "cmax", axes=[3], keepdims=1)
    cinv = sub("one", cocc, "cinv")
    cpen = mul(cinv, "big", "cpen")
    cmasked = add(cw, cpen, "cmasked")
    cmin = node("ReduceMin", [cmasked], "cmin", axes=[3], keepdims=1)

    rpeak = node("ReduceMax", [rprof], "rpeak", axes=[2], keepdims=1)
    cpeak = node("ReduceMax", [cprof], "cpeak", axes=[3], keepdims=1)
    hor = clip(sub(rpeak, "one", "hor_raw"), "hor")
    ver = clip(sub(cpeak, "one", "ver_raw"), "ver")

    # Endpoint coordinate one-hots also select their dynamic colors.
    rmin_oh = onehot("iota_r", rmin, "rmin_oh")
    rmax_oh = onehot("iota_r", rmax, "rmax_oh")
    cmin_oh = onehot("iota_c", cmin, "cmin_oh")
    cmax_oh = onehot("iota_c", cmax, "cmax_oh")
    h_left_ep = mul(rmin_oh, cmin_oh, "h_left_ep")
    h_right_ep = mul(rmin_oh, cmax_oh, "h_right_ep")
    v_top_ep = mul(rmin_oh, cmin_oh, "v_top_ep")
    v_bottom_ep = mul(rmax_oh, cmin_oh, "v_bottom_ep")

    selectors: dict[str, str] = {}
    for name, ep in (("hl", h_left_ep), ("hr", h_right_ep), ("vt", v_top_ep), ("vb", v_bottom_ep)):
        picked = mul("input", ep, name + "_picked")
        selectors[name] = node("ReduceSum", [picked], name + "_sel", axes=[2, 3], keepdims=1)

    # Horizontal brackets. m is the left of the two central hook columns.
    hsum = add(cmin, cmax, "hsum")
    hsum1 = sub(hsum, "one", "hsum1")
    hhalf = node("Div", [hsum1, "two"], "hhalf")
    hm = node("Floor", [hhalf], "hm")
    hlbar = sub(hm, "one", "hlbar")
    hrhook = add(hm, "one", "hrhook")
    hrbar = add(hm, "two", "hrbar")
    rminus2 = sub(rmin, "two", "rminus2")
    rplus2 = add(rmin, "two", "rplus2")
    hbar_rows = inclusive("iota_r", rminus2, rplus2, "hbar_rows")
    hhook_rows = union([onehot("iota_r", rminus2, "hrm2"), onehot("iota_r", rplus2, "hrp2")], "hhook_rows")

    h_lstem = mul(rmin_oh, inclusive("iota_c", cmin, hlbar, "h_lstem_cols"), "h_lstem")
    h_lbar = mul(hbar_rows, onehot("iota_c", hlbar, "hlbar_oh"), "h_lbar")
    h_lhooks = mul(hhook_rows, onehot("iota_c", hm, "hlhook_oh"), "h_lhooks")
    h_lmask = mul(union([h_lstem, h_lbar, h_lhooks], "h_lshape"), hor, "h_lmask")

    h_rstem = mul(rmin_oh, inclusive("iota_c", hrbar, cmax, "h_rstem_cols"), "h_rstem")
    h_rbar = mul(hbar_rows, onehot("iota_c", hrbar, "hrbar_oh"), "h_rbar")
    h_rhooks = mul(hhook_rows, onehot("iota_c", hrhook, "hrhook_oh"), "h_rhooks")
    h_rmask = mul(union([h_rstem, h_rbar, h_rhooks], "h_rshape"), hor, "h_rmask")

    # Vertical brackets. m is the upper of the two central hook rows.
    vsum = add(rmin, rmax, "vsum")
    vsum1 = sub(vsum, "one", "vsum1")
    vhalf = node("Div", [vsum1, "two"], "vhalf")
    vm = node("Floor", [vhalf], "vm")
    vtbar = sub(vm, "one", "vtbar")
    vbhook = add(vm, "one", "vbhook")
    vbbar = add(vm, "two", "vbbar")
    cminus2 = sub(cmin, "two", "cminus2")
    cplus2 = add(cmin, "two", "cplus2")
    vbar_cols = inclusive("iota_c", cminus2, cplus2, "vbar_cols")
    vhook_cols = union([onehot("iota_c", cminus2, "vcm2"), onehot("iota_c", cplus2, "vcp2")], "vhook_cols")

    v_tstem = mul(inclusive("iota_r", rmin, vtbar, "v_tstem_rows"), cmin_oh, "v_tstem")
    v_tbar = mul(onehot("iota_r", vtbar, "vtbar_oh"), vbar_cols, "v_tbar")
    v_thooks = mul(onehot("iota_r", vm, "vthook_oh"), vhook_cols, "v_thooks")
    v_tmask = mul(union([v_tstem, v_tbar, v_thooks], "v_tshape"), ver, "v_tmask")

    v_bstem = mul(inclusive("iota_r", vbbar, rmax, "v_bstem_rows"), cmin_oh, "v_bstem")
    v_bbar = mul(onehot("iota_r", vbbar, "vbbar_oh"), vbar_cols, "v_bbar")
    v_bhooks = mul(onehot("iota_r", vbhook, "vbhook_oh"), vhook_cols, "v_bhooks")
    v_bmask = mul(union([v_bstem, v_bbar, v_bhooks], "v_bshape"), ver, "v_bmask")

    colored: list[str] = []
    for name, mask, sel in (
        ("hl", h_lmask, selectors["hl"]),
        ("hr", h_rmask, selectors["hr"]),
        ("vt", v_tmask, selectors["vt"]),
        ("vb", v_bmask, selectors["vb"]),
    ):
        spatial = mul(mask, present, name + "_active")
        colored.append(mul(spatial, sel, name + "_color"))
    fg = colored[0]
    for k, term in enumerate(colored[1:], 1):
        fg = add(fg, term, f"fg_add{k}")
    any_raw = node("ReduceSum", [fg], "any_raw", axes=[1], keepdims=1)
    any_drawn = clip(any_raw, "any_drawn")
    bg_mask = sub(present, any_drawn, "bg_mask")
    bg_out = mul(bg_mask, "bg_chan", "bg_out")
    node("Add", [fg, bg_out], "output")

    graph = onnx.helper.make_graph(n, "wf2_brackets", [inp], [out], initializers)
    return onnx.helper.make_model(graph, ir_version=U._IR_VERSION, opset_imports=U._OPSET_IMPORTS)


def verify(path: Path, examples: dict) -> tuple[int, int, int, float]:
    model = onnx.load(path)
    san = U.sanitize_model(model)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_profiling = True
    opts.profile_file_prefix = str(OUT_DIR / "profile_task284")
    sess = ort.InferenceSession(san.SerializeToString(), opts)
    r1, w1, _ = U.verify_subset(sess, examples["train"] + examples["test"])
    r2, w2, _ = U.verify_subset(sess, examples["arc-gen"])
    trace = sess.end_profiling()
    memory, params = U.score_network(san, trace)
    points = max(1.0, 25.0 - math.log(memory + params))
    print(f"train+test: {r1} right, {w1} wrong")
    print(f"arc-gen: {r2} right, {w2} wrong")
    print(f"memory={memory} params={params} estimated_points={points:.6f}")
    return w1 + w2, int(memory), int(params), float(points)


def main() -> int:
    OUT_DIR.joinpath("models").mkdir(parents=True, exist_ok=True)
    data_path = ROOT / "data" / "raw" / "neurogolf-2026" / f"task{TASK:03d}.json"
    examples = json.loads(data_path.read_text())
    model = make_model()
    onnx.checker.check_model(model)
    onnx.save(model, MODEL_PATH)
    wrong, memory, params, points = verify(MODEL_PATH, examples)
    metrics = {
        "task": TASK,
        "wrong_count": wrong,
        "memory": memory,
        "params": params,
        "estimated_points": points,
        "model_path": str(MODEL_PATH),
        "generalizing": True,
        "rule": "Two aligned colored dots dynamically grow midpoint brackets with stems, five-cell perpendicular bars, and inward hooks.",
    }
    OUT_DIR.joinpath("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if wrong:
        MODEL_PATH.unlink(missing_ok=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
