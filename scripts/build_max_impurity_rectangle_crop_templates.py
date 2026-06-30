#!/usr/bin/env python3
"""Max-impurity rectangle crop ONNX templates.

Rule family (task216): several solid rectangles of 1s with sparse 2-impurities
lie on background. Output = the rectangle containing the most 2s, cropped to
its bounding box and translated to the origin.

Per-cell rectangle extents come from horizontal/vertical run boundaries
(log-step running max of barrier indices via constant shift MatMuls). The
2-count of each cell's rectangle is cum2[r] - cum2[l-1] summed over the
vertical run via a second cumulative sum, with the dynamic indices applied
through per-cell one-hot tensors relu(1 - (idx - m)^2) and batched MatMuls.
The argmax rectangle is selected with an exact max-equality one-hot and
translated to the origin exactly like the minority-crop template.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402


CHANNELS = 10
HEIGHT = 30
WIDTH = 30
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)
BIG = 100.0
SHIFTS = (1, 2, 4, 8, 16)


@dataclass
class MaxImpurityResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(g: np.ndarray, oshape: tuple[int, int]) -> np.ndarray | str:
    if not set(np.unique(g)) <= {0, 1, 2}:
        return "colors beyond {0,1,2}"
    H, W = g.shape
    nz = (g != 0).astype(int)
    x2 = (g == 2).astype(int)
    l = np.zeros((H, W), int)
    r = np.zeros((H, W), int)
    t = np.zeros((H, W), int)
    b = np.zeros((H, W), int)
    for i in range(H):
        last = -1
        for j in range(W):
            if nz[i, j] == 0:
                last = j
            l[i, j] = last + 1
        nxt = W
        for j in range(W - 1, -1, -1):
            if nz[i, j] == 0:
                nxt = j
            r[i, j] = nxt - 1
    for j in range(W):
        last = -1
        for i in range(H):
            if nz[i, j] == 0:
                last = i
            t[i, j] = last + 1
        nxt = H
        for i in range(H - 1, -1, -1):
            if nz[i, j] == 0:
                nxt = i
            b[i, j] = nxt - 1
    cum2 = np.concatenate([np.zeros((H, 1), int), np.cumsum(x2, axis=1)], axis=1)
    h2 = cum2[np.arange(H)[:, None], r + 1] - cum2[np.arange(H)[:, None], l]
    cv = np.concatenate([np.zeros((1, W)), np.cumsum(h2, axis=0)], axis=0)
    tot = (cv[b + 1, np.arange(W)[None, :]] - cv[t, np.arange(W)[None, :]]) * nz
    mx = tot.max()
    if mx <= 0:
        return "no impurities"
    second = tot[(tot < mx) & (nz == 1)]
    if len(second) and mx - second.max() < 2:
        return "max 2-count margin below 2 (one-hot would be inexact)"
    chosen = (tot == mx) & (nz == 1)
    rs, cs = np.where(chosen)
    box = g[rs.min() : rs.max() + 1, cs.min() : cs.max() + 1]
    if not np.all(box != 0):
        return "chosen region is not a solid rectangle"
    if box.shape != oshape:
        return f"box shape {box.shape} != output {oshape}"
    return box


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = predict(i, o.shape)
        if isinstance(pred, str):
            return pred
        if not np.array_equal(pred, o):
            return "output is not the max-impurity rectangle"
    return None


def _onehot_chain(src3: str, out: str) -> list[onnx.NodeProto]:
    """One-hot tensors (30,30,30): relu(1 - (src3 - m)^2) over iota_m."""
    return [
        onnx.helper.make_node("Sub", [src3, "iota_m"], [f"{out}_d"]),
        onnx.helper.make_node("Mul", [f"{out}_d", f"{out}_d"], [f"{out}_sq"]),
        onnx.helper.make_node("Sub", ["one", f"{out}_sq"], [f"{out}_raw"]),
        onnx.helper.make_node("Relu", [f"{out}_raw"], [out]),
    ]


def make_max_impurity_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.asarray([2], dtype=np.int64), name="idx2"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, WIDTH), name="iota_m"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(2.0, dtype=np.float32), name="two"),
        numpy_helper.from_array(np.asarray(30.0, dtype=np.float32), name="thirty"),
        numpy_helper.from_array(np.asarray(31.0, dtype=np.float32), name="thirty1"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
        numpy_helper.from_array(np.asarray([HEIGHT, WIDTH, 1], dtype=np.int64), name="shape_hw1"),
        numpy_helper.from_array(np.asarray([1, 1, HEIGHT, WIDTH], dtype=np.int64), name="shape_11hw"),
        # Cumulative-sum matrices: CUMR[j', j] = 1 iff j' <= j (row prefix sums
        # via right-MatMul); CUMD[i, k] = 1 iff k <= i (column prefix sums via
        # left-MatMul).
        numpy_helper.from_array(np.triu(np.ones((WIDTH, WIDTH), dtype=np.float32)), name="cum_right"),
        numpy_helper.from_array(np.tril(np.ones((HEIGHT, HEIGHT), dtype=np.float32)), name="cum_down"),
    ]
    for d in SHIFTS:
        m = np.zeros((WIDTH, WIDTH), dtype=np.float32)
        for a in range(WIDTH - d):
            m[a, a + d] = 1.0
        initializers.append(numpy_helper.from_array(m, name=f"sh{d}"))
        initializers.append(numpy_helper.from_array(m.T.copy(), name=f"sh{d}t"))

    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["marked"], ["nz_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["nz_raw"], ["nz"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "nz"], ["bar"]),
        onnx.helper.make_node("Gather", ["input", "idx2"], ["x2"], axis=1),
        # ---- horizontal run boundaries ----
        # last barrier <= j: prefix max of (j+2 at barriers, 1 elsewhere).
        onnx.helper.make_node("Add", ["iota_c", "two"], ["iota_c_p2"]),
        onnx.helper.make_node("Mul", ["bar", "iota_c_p2"], ["lv_bar"]),
        onnx.helper.make_node("Sub", ["one", "bar"], ["bar_inv"]),
        onnx.helper.make_node("Add", ["lv_bar", "bar_inv"], ["lv0"]),
        # next barrier >= j: suffix max of (31-j at barriers, 1 elsewhere).
        onnx.helper.make_node("Sub", ["thirty1", "iota_c"], ["iota_c_r"]),
        onnx.helper.make_node("Mul", ["bar", "iota_c_r"], ["rv_bar"]),
        onnx.helper.make_node("Add", ["rv_bar", "bar_inv"], ["rv0"]),
        # ---- vertical run boundaries ----
        onnx.helper.make_node("Add", ["iota_r", "two"], ["iota_r_p2"]),
        onnx.helper.make_node("Mul", ["bar", "iota_r_p2"], ["tv_bar"]),
        onnx.helper.make_node("Add", ["tv_bar", "bar_inv"], ["tv0"]),
        onnx.helper.make_node("Sub", ["thirty1", "iota_r"], ["iota_r_r"]),
        onnx.helper.make_node("Mul", ["bar", "iota_r_r"], ["bv_bar"]),
        onnx.helper.make_node("Add", ["bv_bar", "bar_inv"], ["bv0"]),
    ]
    lv, rv, tv, bv = "lv0", "rv0", "tv0", "bv0"
    for d in SHIFTS:
        nodes += [
            # right-moving prefix max (values travel toward larger j).
            onnx.helper.make_node("MatMul", [lv, f"sh{d}"], [f"lv_s{d}"]),
            onnx.helper.make_node("Max", [lv, f"lv_s{d}"], [f"lv{d}"]),
            # left-moving suffix max.
            onnx.helper.make_node("MatMul", [rv, f"sh{d}t"], [f"rv_s{d}"]),
            onnx.helper.make_node("Max", [rv, f"rv_s{d}"], [f"rv{d}"]),
            # down-moving prefix max (rows).
            onnx.helper.make_node("MatMul", [f"sh{d}t", tv], [f"tv_s{d}"]),
            onnx.helper.make_node("Max", [tv, f"tv_s{d}"], [f"tv{d}"]),
            # up-moving suffix max.
            onnx.helper.make_node("MatMul", [f"sh{d}", bv], [f"bv_s{d}"]),
            onnx.helper.make_node("Max", [bv, f"bv_s{d}"], [f"bv{d}"]),
        ]
        lv, rv, tv, bv = f"lv{d}", f"rv{d}", f"tv{d}", f"bv{d}"
    nodes += [
        onnx.helper.make_node("Sub", [lv, "two"], ["lbar"]),      # l - 1
        onnx.helper.make_node("Sub", ["thirty", rv], ["rend"]),   # r
        onnx.helper.make_node("Sub", [tv, "two"], ["tbar"]),      # t - 1
        onnx.helper.make_node("Sub", ["thirty", bv], ["bend"]),   # b
        # ---- 2-count of each cell's rectangle ----
        onnx.helper.make_node("MatMul", ["x2", "cum_right"], ["cum2"]),
        onnx.helper.make_node("Reshape", ["rend", "shape_hw1"], ["rend3"]),
        onnx.helper.make_node("Reshape", ["lbar", "shape_hw1"], ["lbar3"]),
    ]
    nodes += _onehot_chain("rend3", "oh_r")
    nodes += _onehot_chain("lbar3", "oh_l")
    nodes += [
        onnx.helper.make_node("Sub", ["oh_r", "oh_l"], ["pick_h"]),
        onnx.helper.make_node("Reshape", ["cum2", "shape_hw1"], ["cum2_3"]),
        onnx.helper.make_node("MatMul", ["pick_h", "cum2_3"], ["h2_3"]),
        onnx.helper.make_node("Reshape", ["h2_3", "shape_11hw"], ["h2"]),
        onnx.helper.make_node("MatMul", ["cum_down", "h2"], ["cumv"]),
        # vertical gather in transposed (batch = column) order.
        onnx.helper.make_node("Transpose", ["bend"], ["bend_t"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("Transpose", ["tbar"], ["tbar_t"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("Reshape", ["bend_t", "shape_hw1"], ["bend3"]),
        onnx.helper.make_node("Reshape", ["tbar_t", "shape_hw1"], ["tbar3"]),
    ]
    nodes += _onehot_chain("bend3", "oh_b")
    nodes += _onehot_chain("tbar3", "oh_t")
    nodes += [
        onnx.helper.make_node("Sub", ["oh_b", "oh_t"], ["pick_v"]),
        onnx.helper.make_node("Transpose", ["cumv"], ["cumv_t"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("Reshape", ["cumv_t", "shape_hw1"], ["cumv3"]),
        onnx.helper.make_node("MatMul", ["pick_v", "cumv3"], ["tot3"]),
        onnx.helper.make_node("Reshape", ["tot3", "shape_11hw"], ["tot_t"]),
        onnx.helper.make_node("Transpose", ["tot_t"], ["tot_grid"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("Mul", ["tot_grid", "nz"], ["tot"]),
        # ---- argmax rectangle ----
        onnx.helper.make_node("ReduceMax", ["tot"], ["tot_max"], keepdims=1),
        onnx.helper.make_node("Sub", ["tot", "tot_max"], ["td"]),
        onnx.helper.make_node("Mul", ["td", "td"], ["td_sq"]),
        onnx.helper.make_node("Sub", ["one", "td_sq"], ["ch_raw"]),
        onnx.helper.make_node("Relu", ["ch_raw"], ["ch_rel"]),
        onnx.helper.make_node("Mul", ["ch_rel", "nz"], ["chosen"]),
        onnx.helper.make_node("Mul", ["input", "chosen"], ["content"]),
        # ---- bbox of the chosen rectangle ----
        onnx.helper.make_node("ReduceSum", ["chosen"], ["row_prof_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_prof_raw"], ["row_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_prof", "iota_r"], ["row_pos"]),
        onnx.helper.make_node("ReduceMax", ["row_pos"], ["r_max"], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "row_prof"], ["row_inv"]),
        onnx.helper.make_node("Mul", ["row_inv", "big"], ["row_pen"]),
        onnx.helper.make_node("Add", ["row_pos", "row_pen"], ["row_masked"]),
        onnx.helper.make_node("ReduceMin", ["row_masked"], ["r_min"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["chosen"], ["col_prof_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_prof_raw"], ["col_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["col_prof", "iota_c"], ["col_pos"]),
        onnx.helper.make_node("ReduceMax", ["col_pos"], ["c_max"], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "col_prof"], ["col_inv"]),
        onnx.helper.make_node("Mul", ["col_inv", "big"], ["col_pen"]),
        onnx.helper.make_node("Add", ["col_pos", "col_pen"], ["col_masked"]),
        onnx.helper.make_node("ReduceMin", ["col_masked"], ["c_min"], keepdims=1),
        # ---- translate to the origin, extent mask, background fill ----
        onnx.helper.make_node("Sub", ["r_max", "r_min"], ["box_h_m1"]),
        onnx.helper.make_node("Add", ["box_h_m1", "one"], ["box_h"]),
        onnx.helper.make_node("Sub", ["c_max", "c_min"], ["box_w_m1"]),
        onnx.helper.make_node("Add", ["box_w_m1", "one"], ["box_w"]),
        onnx.helper.make_node("Sub", ["box_h", "iota_r"], ["row_ok_raw"]),
        onnx.helper.make_node("Clip", ["row_ok_raw"], ["row_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["box_w", "iota_c"], ["col_ok_raw"]),
        onnx.helper.make_node("Clip", ["col_ok_raw"], ["col_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_ok", "col_ok"], ["out_mask"]),
        onnx.helper.make_node("Sub", ["iota_c", "iota_r"], ["ci_diff"]),
        onnx.helper.make_node("Sub", ["ci_diff", "r_min"], ["tr_d"]),
        onnx.helper.make_node("Mul", ["tr_d", "tr_d"], ["tr_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tr_dsq"], ["tr_raw"]),
        onnx.helper.make_node("Relu", ["tr_raw"], ["t_rows"]),
        onnx.helper.make_node("Sub", ["iota_r", "iota_c"], ["ic_diff"]),
        onnx.helper.make_node("Sub", ["ic_diff", "c_min"], ["tc_d"]),
        onnx.helper.make_node("Mul", ["tc_d", "tc_d"], ["tc_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tc_dsq"], ["tc_raw"]),
        onnx.helper.make_node("Relu", ["tc_raw"], ["t_cols"]),
        onnx.helper.make_node("MatMul", ["t_rows", "content"], ["shift_r"]),
        onnx.helper.make_node("MatMul", ["shift_r", "t_cols"], ["moved"]),
        onnx.helper.make_node("ReduceSum", ["moved"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["out_mask", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["moved", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "max_impurity_rectangle_crop", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
    if model_path.stat().st_size > FILESIZE_LIMIT:
        raise RuntimeError(f"model file exceeds limit: {model_path.stat().st_size} bytes")
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize_model failed")
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(model_path.parent / f"profile_task{task_num:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    right, wrong, _ = ng.verify_subset(session, examples)
    trace_path = session.end_profiling()
    if wrong:
        raise RuntimeError(f"{wrong} examples failed ({right} passed)")
    memory, params = ng.score_network(sanitized, trace_path)
    if memory is None or params is None or memory < 0 or params < 0:
        raise RuntimeError("cost measurement failed")
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return int(memory), int(params), float(points)


def build_task(task_path: Path, model_dir: Path) -> MaxImpurityResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = MaxImpurityResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_max_impurity_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return MaxImpurityResult(
        task=task_num,
        status="solved",
        examples=len(examples),
        memory=memory,
        params=params,
        estimated_points=points,
        model_path=str(model_path),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"max_impurity_rectangle_crop_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results = []
    for idx, task_path in enumerate(task_paths, 1):
        result = build_task(task_path, model_dir)
        results.append(result)
        if result.status == "solved":
            print(
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved "
                f"mem={result.memory} params={result.params} est_points={result.estimated_points:.3f}",
                flush=True,
            )
        else:
            print(f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} {result.status}: {result.reason}", flush=True)

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(result) for result in results], indent=2) + "\n")
    solved = [result for result in results if result.status == "solved"]
    summary = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "metrics_path": str(metrics_path),
        "tasks_considered": len(results),
        "tasks_solved": len(solved),
        "estimated_points": sum(result.estimated_points or 0.0 for result in solved),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
