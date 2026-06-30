#!/usr/bin/env python3
"""Aligned dot-pair connector ONNX templates (task350).

Rule family: a cell becomes 8 iff it is color 0 and has a color-1 cell both
to its left AND right in its row, or both above AND below in its column;
the 1-endpoints stay. Directional prefix-ORs are constant triangular-ones
MatMuls on the channel-1 mask, so the model generalizes to any layout.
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
DOT_COLOR = 1
FILL_COLOR = 8


@dataclass
class DotPairConnectResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray:
    mask = grid == DOT_COLOR
    left = np.maximum.accumulate(mask, axis=1)
    right = np.maximum.accumulate(mask[:, ::-1], axis=1)[:, ::-1]
    up = np.maximum.accumulate(mask, axis=0)
    down = np.maximum.accumulate(mask[::-1], axis=0)[::-1]
    out = grid.copy()
    out[(~mask) & ((left & right) | (up & down)) & (grid == 0)] = FILL_COLOR
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        if not np.array_equal(predict(i), o):
            return "output is not the aligned dot-pair connection"
    return None


def make_dot_pair_connect_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    sel_dot = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_dot[0, DOT_COLOR, 0, 0] = 1.0
    sel_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_bg[0, 0, 0, 0] = 1.0
    onehot_fill = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_fill[0, FILL_COLOR, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(sel_dot, name="sel_dot"),
        numpy_helper.from_array(sel_bg, name="sel_bg"),
        numpy_helper.from_array(onehot_fill, name="onehot_fill"),
        numpy_helper.from_array(np.triu(np.ones((HEIGHT, WIDTH), dtype=np.float32)), name="triu"),
        numpy_helper.from_array(np.tril(np.ones((HEIGHT, WIDTH), dtype=np.float32)), name="tril"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "sel_dot"], ["dot_marked"]),
        onnx.helper.make_node("ReduceSum", ["dot_marked"], ["m1"], axes=[1], keepdims=1),
        # Prefix-OR in the four directions via triangular-ones MatMuls.
        onnx.helper.make_node("MatMul", ["m1", "triu"], ["left_raw"]),
        onnx.helper.make_node("Clip", ["left_raw"], ["left"], min=0.0, max=1.0),
        onnx.helper.make_node("MatMul", ["m1", "tril"], ["right_raw"]),
        onnx.helper.make_node("Clip", ["right_raw"], ["right"], min=0.0, max=1.0),
        onnx.helper.make_node("MatMul", ["tril", "m1"], ["up_raw"]),
        onnx.helper.make_node("Clip", ["up_raw"], ["up"], min=0.0, max=1.0),
        onnx.helper.make_node("MatMul", ["triu", "m1"], ["down_raw"]),
        onnx.helper.make_node("Clip", ["down_raw"], ["down"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["left", "right"], ["h_between"]),
        onnx.helper.make_node("Mul", ["up", "down"], ["v_between"]),
        onnx.helper.make_node("Add", ["h_between", "v_between"], ["between_raw"]),
        onnx.helper.make_node("Clip", ["between_raw"], ["between"], min=0.0, max=1.0),
        # Paint only real color-0 cells (channel 0 is zero in the padding).
        onnx.helper.make_node("Mul", ["input", "sel_bg"], ["bg_marked"]),
        onnx.helper.make_node("ReduceSum", ["bg_marked"], ["ch0"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["between", "ch0"], ["fill"]),
        onnx.helper.make_node("Sub", ["one", "fill"], ["keep"]),
        onnx.helper.make_node("Mul", ["input", "keep"], ["kept"]),
        onnx.helper.make_node("Mul", ["fill", "onehot_fill"], ["fill_chan"]),
        onnx.helper.make_node("Add", ["kept", "fill_chan"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "dot_pair_connect", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> DotPairConnectResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = DotPairConnectResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_dot_pair_connect_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return DotPairConnectResult(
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
    run_dir = args.work_dir / f"dot_pair_connect_{timestamp}"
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
