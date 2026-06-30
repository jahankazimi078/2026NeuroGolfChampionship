#!/usr/bin/env python3
"""Slide-to-contact ONNX templates: a movable object slides flush to a static one.

Rule family (task008-style): the input has a movable object (one color) and a
static object (another color) whose bounding boxes overlap on exactly one
axis. The movable object translates along the other axis until its bounding
box touches the static object's. The dynamic translation offset k is computed
from bounding-box extremes (ReduceMin/ReduceMax over projections) and applied
with a MatMul against the computed shift permutation matrix
relu(1 - (i - j - k)^2), which works for any integer k of either sign.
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


@dataclass
class SlideContactResult:
    task: int
    status: str
    mover_color: int | None = None
    static_color: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray, mover: int, static: int) -> np.ndarray | None:
    m = np.argwhere(grid == mover)
    s = np.argwhere(grid == static)
    if not len(m) or not len(s):
        return None
    mr0, mr1 = m[:, 0].min(), m[:, 0].max()
    mc0, mc1 = m[:, 1].min(), m[:, 1].max()
    sr0, sr1 = s[:, 0].min(), s[:, 0].max()
    sc0, sc1 = s[:, 1].min(), s[:, 1].max()
    col_overlap = not (mc1 < sc0 or sc1 < mc0)
    row_overlap = not (mr1 < sr0 or sr1 < mr0)
    pred = grid.copy()
    for r, c in m:
        pred[r, c] = 0
    if col_overlap and not row_overlap:
        dr = (sr0 - mr1 - 1) if mr1 < sr0 else (sr1 - mr0 + 1)
        for r, c in m:
            pred[r + dr, c] = mover
    elif row_overlap and not col_overlap:
        dc = (sc0 - mc1 - 1) if mc1 < sc0 else (sc1 - mc0 + 1)
        for r, c in m:
            pred[r, c + dc] = mover
    else:
        return None
    return pred


def detect_rule(examples: list[dict]) -> tuple[int, int] | str:
    mover_color: int | None = None
    static_color: int | None = None
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        colors = [int(c) for c in np.unique(i[i != 0])]
        if len(colors) != 2:
            return "input does not have exactly two colors"
        moved = [c for c in colors
                 if not np.array_equal(np.argwhere(i == c), np.argwhere(o == c))]
        still = [c for c in colors if c not in moved]
        if len(moved) != 1 or len(still) != 1:
            return "no unique mover/static pair"
        if mover_color is None:
            mover_color, static_color = moved[0], still[0]
        elif mover_color != moved[0] or static_color != still[0]:
            return "mover/static colors vary across examples"
        pred = predict(i, mover_color, static_color)
        if pred is None or not np.array_equal(pred, o):
            return "output is not a slide-to-contact move"
    if mover_color is None:
        return "no examples"
    return mover_color, static_color


def bbox_nodes(prefix: str, mask: str) -> list[onnx.NodeProto]:
    """Bounding-box extremes of a (1,1,30,30) mask along both axes."""
    nodes = []
    for axis, iota, tag in ((3, "iota_r", "r"), (2, "iota_c", "c")):
        nodes += [
            onnx.helper.make_node("ReduceSum", [mask], [f"{prefix}_{tag}prof_raw"], axes=[axis], keepdims=1),
            onnx.helper.make_node("Clip", [f"{prefix}_{tag}prof_raw"], [f"{prefix}_{tag}prof"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"{prefix}_{tag}prof", iota], [f"{prefix}_{tag}w"]),
            onnx.helper.make_node("ReduceMax", [f"{prefix}_{tag}w"], [f"{prefix}_{tag}1"], keepdims=1),
            onnx.helper.make_node("Sub", ["one", f"{prefix}_{tag}prof"], [f"{prefix}_{tag}inv"]),
            onnx.helper.make_node("Mul", [f"{prefix}_{tag}inv", "big"], [f"{prefix}_{tag}big"]),
            onnx.helper.make_node("Add", [f"{prefix}_{tag}w", f"{prefix}_{tag}big"], [f"{prefix}_{tag}masked"]),
            onnx.helper.make_node("ReduceMin", [f"{prefix}_{tag}masked"], [f"{prefix}_{tag}0"], keepdims=1),
        ]
    return nodes


def make_slide_contact_model(mover: int, static: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    onehot_mover = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_mover[0, mover, 0, 0] = 1.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(np.asarray([mover], dtype=np.int64), name="mover_idx"),
        numpy_helper.from_array(np.asarray([static], dtype=np.int64), name="static_idx"),
        numpy_helper.from_array(onehot_mover, name="onehot_mover"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="midx_i"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="midx_j"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]
    nodes = [
        onnx.helper.make_node("Gather", ["input", "mover_idx"], ["m_mask"], axis=1),
        onnx.helper.make_node("Gather", ["input", "static_idx"], ["s_mask"], axis=1),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
    ]
    nodes += bbox_nodes("m", "m_mask")
    nodes += bbox_nodes("s", "s_mask")
    nodes += [
        # Axis overlap tests: a >= b as clip(a - b + 1, 0, 1).
        onnx.helper.make_node("Sub", ["m_c1", "s_c0"], ["co1_raw"]),
        onnx.helper.make_node("Add", ["co1_raw", "one"], ["co1_m"]),
        onnx.helper.make_node("Clip", ["co1_m"], ["co1"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["s_c1", "m_c0"], ["co2_raw"]),
        onnx.helper.make_node("Add", ["co2_raw", "one"], ["co2_m"]),
        onnx.helper.make_node("Clip", ["co2_m"], ["co2"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["co1", "co2"], ["col_overlap"]),
        onnx.helper.make_node("Sub", ["one", "col_overlap"], ["row_mode"]),
        # Vertical offset: above (m_r1 < s_r0) -> s_r0 - m_r1 - 1 else s_r1 - m_r0 + 1.
        onnx.helper.make_node("Sub", ["s_r0", "m_r1"], ["above_gap"]),
        onnx.helper.make_node("Clip", ["above_gap"], ["above_flag"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["above_gap", "one"], ["k_above"]),
        onnx.helper.make_node("Sub", ["s_r1", "m_r0"], ["below_gap"]),
        onnx.helper.make_node("Add", ["below_gap", "one"], ["k_below"]),
        onnx.helper.make_node("Mul", ["k_above", "above_flag"], ["kv_a"]),
        onnx.helper.make_node("Sub", ["one", "above_flag"], ["below_flag"]),
        onnx.helper.make_node("Mul", ["k_below", "below_flag"], ["kv_b"]),
        onnx.helper.make_node("Add", ["kv_a", "kv_b"], ["k_vert"]),
        # Horizontal offset symmetric.
        onnx.helper.make_node("Sub", ["s_c0", "m_c1"], ["left_gap"]),
        onnx.helper.make_node("Clip", ["left_gap"], ["left_flag"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["left_gap", "one"], ["k_left"]),
        onnx.helper.make_node("Sub", ["s_c1", "m_c0"], ["right_gap"]),
        onnx.helper.make_node("Add", ["right_gap", "one"], ["k_right"]),
        onnx.helper.make_node("Mul", ["k_left", "left_flag"], ["kh_a"]),
        onnx.helper.make_node("Sub", ["one", "left_flag"], ["right_flag"]),
        onnx.helper.make_node("Mul", ["k_right", "right_flag"], ["kh_b"]),
        onnx.helper.make_node("Add", ["kh_a", "kh_b"], ["k_horiz"]),
        # Effective offsets gated by mode (inactive axis gets k=0 -> identity).
        onnx.helper.make_node("Mul", ["k_vert", "col_overlap"], ["kv"]),
        onnx.helper.make_node("Mul", ["k_horiz", "row_mode"], ["kh"]),
        # Row-shift matrix Sr[i,j] = 1 iff j = i - kv ; col-shift Sc[j,c] = 1 iff j = c - kh.
        onnx.helper.make_node("Sub", ["midx_i", "midx_j"], ["imj"]),
        onnx.helper.make_node("Sub", ["imj", "kv"], ["sr_off"]),
        onnx.helper.make_node("Mul", ["sr_off", "sr_off"], ["sr_sq"]),
        onnx.helper.make_node("Sub", ["one", "sr_sq"], ["sr_raw"]),
        onnx.helper.make_node("Relu", ["sr_raw"], ["Sr"]),
        onnx.helper.make_node("Add", ["imj", "kh"], ["sc_off_neg"]),
        onnx.helper.make_node("Mul", ["sc_off_neg", "sc_off_neg"], ["sc_sq"]),
        onnx.helper.make_node("Sub", ["one", "sc_sq"], ["sc_raw"]),
        onnx.helper.make_node("Relu", ["sc_raw"], ["Sc"]),
        # Apply both shifts (each is identity when its k is 0).
        onnx.helper.make_node("MatMul", ["Sr", "m_mask"], ["m_v"]),
        onnx.helper.make_node("MatMul", ["m_v", "Sc"], ["m_moved"]),
        # Compose output: mover replaced, static and other content kept.
        onnx.helper.make_node("Mul", ["m_mask", "onehot_mover"], ["m_old_chan"]),
        onnx.helper.make_node("Mul", ["m_moved", "onehot_mover"], ["m_new_chan"]),
        onnx.helper.make_node("Mul", ["m_mask", "onehot_bg"], ["bg_add"]),
        onnx.helper.make_node("Mul", ["m_moved", "onehot_bg"], ["bg_del"]),
        onnx.helper.make_node("Sub", ["input", "m_old_chan"], ["wo_mover"]),
        onnx.helper.make_node("Add", ["wo_mover", "bg_add"], ["wo_mover_bg"]),
        onnx.helper.make_node("Add", ["wo_mover_bg", "m_new_chan"], ["with_new"]),
        onnx.helper.make_node("Sub", ["with_new", "bg_del"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "slide_contact", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> SlideContactResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = SlideContactResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_rule(examples)
    if isinstance(detected, str):
        result.reason = detected
        return result
    mover, static = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_slide_contact_model(mover, static), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return SlideContactResult(
        task=task_num,
        status="solved",
        mover_color=mover,
        static_color=static,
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
    run_dir = args.work_dir / f"slide_contact_{timestamp}"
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
                f"mover={result.mover_color} static={result.static_color} "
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
