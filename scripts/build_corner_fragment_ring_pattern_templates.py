#!/usr/bin/env python3
"""Corner-fragment-ring-pattern ONNX templates: a corner key paints rings.

Rule family (task240, fixed 19x19): a fragment near one corner encodes ring
descriptors: the cell at the corner-diagonal position (d, d) gives ring d's
corner color A_d, and the cell two along the edge (d, d+2) gives its
dotted-edge color B_d (0 = no dots). The output draws, for every ring d,
A_d at the four corners (d,d), (d,18-d), (18-d,d), (18-d,18-d) and B_d at
every second cell along the ring's four edges (offsets d+2, d+4, ...,
exclusive of corners). Equivalently, with m_i = min(i, 18-i) and
m_j = min(j, 18-j): cells with m_i == m_j read A_{m_i}; cells with
|m_i - m_j| even (and nonzero) read B_{min(m_i, m_j)}; all others are
background. The input is symmetrized per channel with the three flips
(fixed permutation MatMuls) so the fragment may sit in any corner, the
descriptor vectors are diagonal extractions, and two static 900x10 lookup
maps scatter them onto the grid.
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
SIZE = 19  # fixed grid size for this family
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class CornerFragmentRingResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    if grid.shape != (SIZE, SIZE):
        return None
    sym = np.maximum.reduce([grid, grid[::-1, :], grid[:, ::-1], grid[::-1, ::-1]])
    corner_colors = [int(sym[d, d]) for d in range(10)]
    dot_colors = [int(sym[d, d + 2]) if d + 2 <= SIZE - 1 else 0 for d in range(10)]
    out = np.zeros_like(grid)
    for i in range(SIZE):
        for j in range(SIZE):
            mi, mj = min(i, SIZE - 1 - i), min(j, SIZE - 1 - j)
            if mi == mj:
                out[i, j] = corner_colors[mi]
            elif (mi - mj) % 2 == 0:
                out[i, j] = dot_colors[min(mi, mj)]
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "grid is not 19x19"
        if not np.array_equal(pred, o):
            return "output is not the corner-fragment ring pattern"
    return None


def make_corner_fragment_ring_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    # Flip permutation about index 18 (used on both sides; rest of 30x30 is 0).
    flip = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for i in range(SIZE):
        flip[i, SIZE - 1 - i] = 1.0
    # Diagonal extractors: main diagonal and +2 superdiagonal.
    diag0 = np.eye(HEIGHT, dtype=np.float32)
    diag2 = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for i in range(HEIGHT - 2):
        diag2[i, i + 2] = 1.0
    # Static lookup maps from ring index d (0..9) to grid cells (row-major 900).
    corner_map = np.zeros((HEIGHT * WIDTH, 10), dtype=np.float32)
    dot_map = np.zeros((HEIGHT * WIDTH, 10), dtype=np.float32)
    for i in range(SIZE):
        for j in range(SIZE):
            mi, mj = min(i, SIZE - 1 - i), min(j, SIZE - 1 - j)
            if mi == mj:
                corner_map[i * WIDTH + j, mi] = 1.0
            elif (mi - mj) % 2 == 0:
                dot_map[i * WIDTH + j, min(mi, mj)] = 1.0
    active = np.zeros((1, 1, HEIGHT, WIDTH), dtype=np.float32)
    active[0, 0, :SIZE, :SIZE] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(flip, name="flip"),
        numpy_helper.from_array(diag0, name="diag0"),
        numpy_helper.from_array(diag2, name="diag2"),
        numpy_helper.from_array(corner_map, name="corner_map"),
        numpy_helper.from_array(dot_map, name="dot_map"),
        numpy_helper.from_array(active, name="active"),
        numpy_helper.from_array(np.arange(10, dtype=np.int64), name="idx10"),
        numpy_helper.from_array(np.asarray([1, CHANNELS, HEIGHT, WIDTH], dtype=np.int64), name="out_shape"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        # Symmetrize the nonzero channels with the three flips.
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("MatMul", ["marked", "flip"], ["flip_h"]),
        onnx.helper.make_node("MatMul", ["flip", "marked"], ["flip_v"]),
        onnx.helper.make_node("MatMul", ["flip_v", "flip"], ["flip_hv"]),
        onnx.helper.make_node("Max", ["marked", "flip_h", "flip_v", "flip_hv"], ["sym"]),
        # Ring descriptor vectors: a[d] = sym[d, d], b[d] = sym[d, d+2].
        onnx.helper.make_node("Mul", ["sym", "diag0"], ["sym_d0"]),
        onnx.helper.make_node("ReduceSum", ["sym_d0"], ["a_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Mul", ["sym", "diag2"], ["sym_d2"]),
        onnx.helper.make_node("ReduceSum", ["sym_d2"], ["b_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Gather", ["a_raw", "idx10"], ["a10"], axis=2),
        onnx.helper.make_node("Gather", ["b_raw", "idx10"], ["b10"], axis=2),
        # Resolve color 0: descriptor one-hot gets the bg channel when empty.
        onnx.helper.make_node("ReduceSum", ["a10"], ["a_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["a_any_raw"], ["a_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "a_any"], ["a_empty"]),
        onnx.helper.make_node("Mul", ["a_empty", "onehot_bg"], ["a_bg"]),
        onnx.helper.make_node("Add", ["a10", "a_bg"], ["a_full"]),
        onnx.helper.make_node("ReduceSum", ["b10"], ["b_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["b_any_raw"], ["b_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "b_any"], ["b_empty"]),
        onnx.helper.make_node("Mul", ["b_empty", "onehot_bg"], ["b_bg"]),
        onnx.helper.make_node("Add", ["b10", "b_bg"], ["b_full"]),
        # Scatter the descriptors onto the grid via the static maps.
        onnx.helper.make_node("MatMul", ["corner_map", "a_full"], ["corner_part"]),
        onnx.helper.make_node("MatMul", ["dot_map", "b_full"], ["dot_part"]),
        onnx.helper.make_node("Add", ["corner_part", "dot_part"], ["fg_flat"]),
        onnx.helper.make_node("Reshape", ["fg_flat", "out_shape"], ["fg"]),
        # Background at the remaining active cells; zero outside 19x19.
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["active", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "corner_fragment_ring_pattern", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> CornerFragmentRingResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = CornerFragmentRingResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_corner_fragment_ring_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return CornerFragmentRingResult(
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
    run_dir = args.work_dir / f"corner_fragment_ring_pattern_{timestamp}"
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
