#!/usr/bin/env python3
"""Aligned-marker span-connect ONNX templates (cluster c7).

Rule family (task350-style): the grid holds isolated marker dots of one color.
Any two markers that share a row are joined by a horizontal segment, and any two
that share a column by a vertical segment; the joining color (``fill``) is drawn
only over background (color-0) cells, leaving every other cell untouched. Because
all markers of a row/column lie between the leftmost and rightmost (resp. top and
bottom) marker, "connect every aligned pair" is exactly "fill the closed span
between the extreme markers of each row and column".

The span is computed with cumulative MatMuls over fixed triangular matrices:
  left[r,c]  = any marker at column <= c   (M @ upper_tri)
  right[r,c] = any marker at column >= c   (M @ lower_tri)
  hspan      = left * right                (closed horizontal span)
and symmetrically for vertical spans via triangular matrices on the row axis.
Marker color and fill color are detected per task and baked as constants.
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


@dataclass
class ConnectSpanResult:
    task: int
    status: str
    marker: int | None = None
    fill: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray, marker: int, fill: int) -> np.ndarray:
    H, W = grid.shape
    M = (grid == marker).astype(np.float32)
    upper = np.triu(np.ones((W, W), dtype=np.float32))  # [k,c]=1 if k<=c
    lower = np.tril(np.ones((W, W), dtype=np.float32))   # [k,c]=1 if k>=c
    left = np.clip(M @ upper, 0, 1)
    right = np.clip(M @ lower, 0, 1)
    hspan = left * right
    dtri = np.tril(np.ones((H, H), dtype=np.float32))    # [r,k]=1 if k<=r
    utri = np.triu(np.ones((H, H), dtype=np.float32))    # [r,k]=1 if k>=r
    up = np.clip(dtri @ M, 0, 1)
    down = np.clip(utri @ M, 0, 1)
    vspan = up * down
    span = np.clip(hspan + vspan, 0, 1)
    add = (span > 0.5) & (grid == 0)
    out = grid.copy()
    out[add] = fill
    return out


def detect_rule(examples: list[dict]) -> tuple[int, int] | str:
    candidates: list[tuple[int, int]] = []
    e0 = examples[0]
    i0, o0 = np.array(e0["input"]), np.array(e0["output"])
    if i0.shape != o0.shape:
        return "input/output shapes differ"
    changed = i0 != o0
    if changed.sum() == 0:
        return "first example has no change"
    fills = [int(c) for c in np.unique(o0[changed])]
    markers = [int(c) for c in np.unique(i0) if c != 0]
    for fill in fills:
        for marker in markers:
            candidates.append((marker, fill))
    for marker, fill in candidates:
        ok = True
        for ex in examples:
            i, o = np.array(ex["input"]), np.array(ex["output"])
            if i.shape != o.shape:
                ok = False
                break
            if not np.array_equal(predict(i, marker, fill), o):
                ok = False
                break
        if ok:
            return (marker, fill)
    return "no (marker, fill) reproduces the span-connect rule"


def make_model(marker: int, fill: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    # Selector that picks the marker channel from the one-hot input.
    sel_marker = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_marker[0, marker, 0, 0] = 1.0
    # One-hot vectors for editing the background and fill channels.
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    onehot_fill = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_fill[0, fill, 0, 0] = 1.0

    upper = np.triu(np.ones((WIDTH, WIDTH), dtype=np.float32))
    lower = np.tril(np.ones((WIDTH, WIDTH), dtype=np.float32))
    dtri = np.tril(np.ones((HEIGHT, HEIGHT), dtype=np.float32))
    utri = np.triu(np.ones((HEIGHT, HEIGHT), dtype=np.float32))

    initializers = [
        numpy_helper.from_array(sel_marker, name="sel_marker"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(onehot_fill, name="onehot_fill"),
        numpy_helper.from_array(upper, name="upper"),
        numpy_helper.from_array(lower, name="lower"),
        numpy_helper.from_array(dtri, name="dtri"),
        numpy_helper.from_array(utri, name="utri"),
    ]

    nodes = [
        # marker mask (1,1,30,30): sum over channels of input * sel_marker.
        onnx.helper.make_node("Mul", ["input", "sel_marker"], ["marker_chan"]),
        onnx.helper.make_node("ReduceSum", ["marker_chan"], ["M"], axes=[1], keepdims=1),
        # horizontal closed span.
        onnx.helper.make_node("MatMul", ["M", "upper"], ["left_raw"]),
        onnx.helper.make_node("Clip", ["left_raw"], ["left"], min=0.0, max=1.0),
        onnx.helper.make_node("MatMul", ["M", "lower"], ["right_raw"]),
        onnx.helper.make_node("Clip", ["right_raw"], ["right"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["left", "right"], ["hspan"]),
        # vertical closed span.
        onnx.helper.make_node("MatMul", ["dtri", "M"], ["up_raw"]),
        onnx.helper.make_node("Clip", ["up_raw"], ["up"], min=0.0, max=1.0),
        onnx.helper.make_node("MatMul", ["utri", "M"], ["down_raw"]),
        onnx.helper.make_node("Clip", ["down_raw"], ["down"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["up", "down"], ["vspan"]),
        # union span.
        onnx.helper.make_node("Add", ["hspan", "vspan"], ["span_raw"]),
        onnx.helper.make_node("Clip", ["span_raw"], ["span"], min=0.0, max=1.0),
        # background channel (real color-0 cells only); padded cells are zero there.
        onnx.helper.make_node("Mul", ["input", "onehot_bg"], ["bg_sel"]),
        onnx.helper.make_node("ReduceSum", ["bg_sel"], ["bg"], axes=[1], keepdims=1),
        # cells to recolor = span AND background.
        onnx.helper.make_node("Mul", ["span", "bg"], ["add"]),
        # new background channel = bg * (1 - add); new fill channel += add.
        onnx.helper.make_node("Sub", ["bg", "add"], ["bg_new"]),
        onnx.helper.make_node("Mul", ["bg_new", "onehot_bg"], ["bg_chan_new"]),
        onnx.helper.make_node("Mul", ["bg", "onehot_bg"], ["bg_chan_old"]),
        onnx.helper.make_node("Mul", ["add", "onehot_fill"], ["fill_chan_add"]),
        # output = input - old_bg_channel + new_bg_channel + fill_add_channel.
        onnx.helper.make_node("Sub", ["input", "bg_chan_old"], ["no_bg"]),
        onnx.helper.make_node("Add", ["no_bg", "bg_chan_new"], ["with_bg"]),
        onnx.helper.make_node("Add", ["with_bg", "fill_chan_add"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "connect_span", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> ConnectSpanResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = ConnectSpanResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_rule(examples)
    if isinstance(detected, str):
        result.reason = detected
        return result
    marker, fill = detected
    result.marker, result.fill = marker, fill
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_model(marker, fill), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return ConnectSpanResult(
        task=task_num,
        status="solved",
        marker=marker,
        fill=fill,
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
    parser.add_argument("--out-slug", type=str, default="wf_connect_span_c7")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    run_dir = args.work_dir / args.out_slug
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
                f"marker={result.marker} fill={result.fill} mem={result.memory} "
                f"params={result.params} est_points={result.estimated_points:.3f}",
                flush=True,
            )
        elif result.status == "failed":
            print(f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} FAILED: {result.reason}", flush=True)

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    solved = [r for r in results if r.status == "solved"]
    summary = {
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "metrics_path": str(metrics_path),
        "tasks_considered": len(results),
        "tasks_solved": len(solved),
        "estimated_points": sum(r.estimated_points or 0.0 for r in solved),
        "solved_tasks": [r.task for r in solved],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
