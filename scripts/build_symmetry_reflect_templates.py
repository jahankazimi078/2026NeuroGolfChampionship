#!/usr/bin/env python3
"""Symmetry-reflect ONNX templates: union of reflections about an X anchor.

Rule family (task117): the grid contains one 5-cell X-shaped anchor object
(corners + center of a 3x3, exactly 5 cells of its color) plus another object.
The output is the union of the input with its reflections across the anchor
center's horizontal axis, vertical axis, and the point reflection. The anchor
center is found inside the graph (per-channel diagonal-neighbor convolution
gated by an exact cell-count-of-5 one-hot), and the dynamic reflections are
MatMuls with matrices M[i,j] = relu(1 - (i + j - 2*center)^2).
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
class SymmetryReflectResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def find_anchor_centers(grid: np.ndarray) -> list[tuple[int, int]]:
    H, W = grid.shape
    centers = []
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            v = grid[r, c]
            if v == 0 or int((grid == v).sum()) != 5:
                continue
            if (
                grid[r - 1, c - 1] == v
                and grid[r - 1, c + 1] == v
                and grid[r + 1, c - 1] == v
                and grid[r + 1, c + 1] == v
            ):
                centers.append((r, c))
    return centers


def predict(grid: np.ndarray) -> np.ndarray | None:
    centers = find_anchor_centers(grid)
    if len(centers) != 1:
        return None
    r0, c0 = centers[0]
    H, W = grid.shape
    out = grid.copy()
    for flip_r in (False, True):
        for flip_c in (False, True):
            t = np.zeros_like(grid)
            for r, c in np.argwhere(grid != 0):
                rr = 2 * r0 - r if flip_r else r
                cc = 2 * c0 - c if flip_c else c
                if not (0 <= rr < H and 0 <= cc < W):
                    return None
                t[rr, cc] = grid[r, c]
            if ((out != 0) & (t != 0) & (out != t)).any():
                return None
            out = np.where(t != 0, t, out)
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "no unique 5-cell X anchor / reflection invalid"
        if not np.array_equal(pred, o):
            return "output is not the union of anchor reflections"
    return None


def make_symmetry_reflect_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    diag_kernel = np.zeros((CHANNELS, 1, 3, 3), dtype=np.float32)
    diag_kernel[:, 0, 0, 0] = 1.0
    diag_kernel[:, 0, 0, 2] = 1.0
    diag_kernel[:, 0, 2, 0] = 1.0
    diag_kernel[:, 0, 2, 2] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(diag_kernel, name="diag_kernel"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
        numpy_helper.from_array(np.asarray(5.0, dtype=np.float32), name="five"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Per-channel diagonal-neighbor counts -> X centers of each color.
        onnx.helper.make_node(
            "Conv", ["marked", "diag_kernel"], ["diagcnt"], group=CHANNELS, pads=[1, 1, 1, 1]
        ),
        onnx.helper.make_node("Sub", ["diagcnt", "three"], ["cand_m3"]),
        onnx.helper.make_node("Relu", ["cand_m3"], ["cand_step"]),
        onnx.helper.make_node("Mul", ["cand_step", "marked"], ["cand"]),
        # Gate by colors whose total cell count is exactly 5 (the pure X).
        onnx.helper.make_node("ReduceSum", ["marked"], ["cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Sub", ["cnt", "five"], ["d5"]),
        onnx.helper.make_node("Mul", ["d5", "d5"], ["d5sq"]),
        onnx.helper.make_node("Sub", ["one", "d5sq"], ["is5_raw"]),
        onnx.helper.make_node("Relu", ["is5_raw"], ["is5"]),
        onnx.helper.make_node("Mul", ["cand", "is5"], ["cand5"]),
        onnx.helper.make_node("ReduceSum", ["cand5"], ["anchor"], axes=[1], keepdims=1),
        # Anchor center coordinates.
        onnx.helper.make_node("Mul", ["anchor", "iota_r"], ["anchor_r"]),
        onnx.helper.make_node("ReduceSum", ["anchor_r"], ["r0"], keepdims=1),
        onnx.helper.make_node("Mul", ["anchor", "iota_c"], ["anchor_c"]),
        onnx.helper.make_node("ReduceSum", ["anchor_c"], ["c0"], keepdims=1),
        # Reflection matrices M[i,j] = relu(1 - (i + j - 2*center)^2).
        onnx.helper.make_node("Add", ["iota_r", "iota_c"], ["s_sum"]),
        onnx.helper.make_node("Add", ["r0", "r0"], ["r0_2"]),
        onnx.helper.make_node("Sub", ["s_sum", "r0_2"], ["dr"]),
        onnx.helper.make_node("Mul", ["dr", "dr"], ["drsq"]),
        onnx.helper.make_node("Sub", ["one", "drsq"], ["mr_raw"]),
        onnx.helper.make_node("Relu", ["mr_raw"], ["m_rows"]),
        onnx.helper.make_node("Add", ["c0", "c0"], ["c0_2"]),
        onnx.helper.make_node("Sub", ["s_sum", "c0_2"], ["dc"]),
        onnx.helper.make_node("Mul", ["dc", "dc"], ["dcsq"]),
        onnx.helper.make_node("Sub", ["one", "dcsq"], ["mc_raw"]),
        onnx.helper.make_node("Relu", ["mc_raw"], ["m_cols"]),
        # Union with row reflection, then with column reflection of that union.
        onnx.helper.make_node("MatMul", ["m_rows", "marked"], ["flip_r"]),
        onnx.helper.make_node("Max", ["marked", "flip_r"], ["u1"]),
        onnx.helper.make_node("MatMul", ["u1", "m_cols"], ["flip_c"]),
        onnx.helper.make_node("Max", ["u1", "flip_c"], ["u2"]),
        onnx.helper.make_node("Mul", ["u2", "present"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "symmetry_reflect", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> SymmetryReflectResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = SymmetryReflectResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_symmetry_reflect_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return SymmetryReflectResult(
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
    run_dir = args.work_dir / f"symmetry_reflect_{timestamp}"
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
