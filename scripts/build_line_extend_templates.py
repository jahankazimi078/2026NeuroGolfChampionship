#!/usr/bin/env python3
"""Line-extension ONNX templates: each dot extends into a full row or column.

Rule family (task024-style): every nonzero dot extends across the whole grid
as a line whose orientation is fixed per color (learned per task), with
horizontal lines drawn over vertical ones at crossings. Row/column masks come
from per-channel projections, so the model generalizes to any dot placement.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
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
class LineExtendResult:
    task: int
    status: str
    orientations: dict = field(default_factory=dict)
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def detect_rule(examples: list[dict]) -> dict[int, str] | str:
    orient: dict[int, set] = {}
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        for r, c in np.argwhere(i != 0):
            col = int(i[r, c])
            h_count = (o[r, :] == col).sum()
            v_count = (o[:, c] == col).sum()
            orient.setdefault(col, set()).add("h" if h_count > v_count else "v")
    if not orient or any(len(v) != 1 for v in orient.values()):
        return "color orientation is not consistent"
    omap = {k: next(iter(v)) for k, v in orient.items()}
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = np.zeros_like(i)
        for r, c in np.argwhere(i != 0):
            if omap[int(i[r, c])] == "v":
                pred[:, c] = i[r, c]
        for r, c in np.argwhere(i != 0):
            if omap[int(i[r, c])] == "h":
                pred[r, :] = i[r, c]
        if not np.array_equal(pred, o):
            return "output is not an oriented line extension"
    return omap


def make_line_extend_model(omap: dict[int, str]) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    vmask = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    hmask = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    for col, d in omap.items():
        (vmask if d == "v" else hmask)[0, col, 0, 0] = 1.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(vmask, name="vsel"),
        numpy_helper.from_array(hmask, name="hsel"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "vsel"], ["vdots"]),
        onnx.helper.make_node("Mul", ["input", "hsel"], ["hdots"]),
        # Per-channel full lines from dot projections.
        onnx.helper.make_node("ReduceSum", ["vdots"], ["vcols_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["vcols_raw"], ["vcols"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["hdots"], ["hrows_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["hrows_raw"], ["hrows"], min=0.0, max=1.0),
        # Horizontal lines override verticals at crossings.
        onnx.helper.make_node("ReduceSum", ["hrows"], ["anyh_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["anyh_raw"], ["anyh"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "anyh"], ["noh"]),
        onnx.helper.make_node("Mul", ["vcols", "noh"], ["vlines"]),
        onnx.helper.make_node("Add", ["vlines", "hrows"], ["fg_raw"]),
        onnx.helper.make_node("Mul", ["fg_raw", "present"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "line_extend", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> LineExtendResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = LineExtendResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_rule(examples)
    if isinstance(detected, str):
        result.reason = detected
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_line_extend_model(detected), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return LineExtendResult(
        task=task_num,
        status="solved",
        orientations={str(k): v for k, v in detected.items()},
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
    run_dir = args.work_dir / f"line_extend_{timestamp}"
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
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved orient={result.orientations} "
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
