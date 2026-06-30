#!/usr/bin/env python3
"""Kronecker-count-tiling ONNX templates: stamp a 3x3 grid by its cell count.

Rule family (task221): the input is a 3x3 grid with n nonzero cells and
z = 9 - n zero cells. The output is (3z)x(3z): the full 3x3 input is stamped
at meta-positions k = 0..n-1 in raster order over a z-by-z meta-grid (meta
cell (k // z, k % z)); the remaining meta cells are all background. The count
n, the meta mask clip(n - b*z - s, 0, 1), and the dynamic 3z output extent are
all computed inside the graph, so the model generalizes to any cell count.
The harness compares the full one-hot tensor thresholded at > 0 with no
argmax/crop, so all channels are forced to exactly zero outside the 3z extent
and the background channel is set inside it.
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
class KroneckerCountTilingResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    if grid.shape != (3, 3):
        return None
    n = int((grid != 0).sum())
    z = 9 - n
    if z <= 0 or n > z * z or 3 * z > HEIGHT:
        return None
    out = np.zeros((3 * z, 3 * z), dtype=grid.dtype)
    for k in range(n):
        b, s = k // z, k % z
        out[3 * b : 3 * b + 3, 3 * s : 3 * s + 3] = grid
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = predict(i)
        if pred is None:
            return "not a 3x3 count-tiling instance"
        if pred.shape != o.shape or not np.array_equal(pred, o):
            return "output is not the count-stamped meta-grid"
    return None


def make_kronecker_count_tiling_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    # Meta-block index per row/col: b(i) = i // 3.
    meta_r = (np.arange(HEIGHT, dtype=np.float32) // 3).reshape(1, 1, HEIGHT, 1)
    meta_c = (np.arange(WIDTH, dtype=np.float32) // 3).reshape(1, 1, 1, WIDTH)
    # Periodic 3x3 tiling matrix: tile[i, r] = 1 iff r == i mod 3.
    tile = np.zeros((HEIGHT, 3), dtype=np.float32)
    tile[np.arange(HEIGHT), np.arange(HEIGHT) % 3] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(meta_r, name="meta_r"),
        numpy_helper.from_array(meta_c, name="meta_c"),
        numpy_helper.from_array(tile, name="tile_rows"),
        numpy_helper.from_array(np.ascontiguousarray(tile.T), name="tile_cols"),
        numpy_helper.from_array(np.arange(3, dtype=np.int64), name="idx3"),
        numpy_helper.from_array(np.asarray(9.0, dtype=np.float32), name="nine"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
    ]
    nodes = [
        # n = nonzero cells, z = 9 - n, extent = 3z.
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["marked"], ["n_cells"], keepdims=1),
        onnx.helper.make_node("Sub", ["nine", "n_cells"], ["z_cells"]),
        onnx.helper.make_node("Mul", ["three", "z_cells"], ["extent_len"]),
        # Stamp mask on the meta-grid: 1 iff b*z + s < n (raster order).
        onnx.helper.make_node("Mul", ["meta_r", "z_cells"], ["meta_bz"]),
        onnx.helper.make_node("Sub", ["n_cells", "meta_bz"], ["meta_t1"]),
        onnx.helper.make_node("Sub", ["meta_t1", "meta_c"], ["meta_t2"]),
        onnx.helper.make_node("Clip", ["meta_t2"], ["stamp_mask"], min=0.0, max=1.0),
        # Output extent mask: rows/cols < 3z.
        onnx.helper.make_node("Sub", ["extent_len", "iota_r"], ["row_ok_raw"]),
        onnx.helper.make_node("Clip", ["row_ok_raw"], ["row_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["extent_len", "iota_c"], ["col_ok_raw"]),
        onnx.helper.make_node("Clip", ["col_ok_raw"], ["col_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_ok", "col_ok"], ["extent"]),
        # Tile the 3x3 input periodically over the full 30x30 grid.
        onnx.helper.make_node("Gather", ["input", "idx3"], ["in_rows"], axis=2),
        onnx.helper.make_node("Gather", ["in_rows", "idx3"], ["in3"], axis=3),
        onnx.helper.make_node("MatMul", ["tile_rows", "in3"], ["tiled_r"]),
        onnx.helper.make_node("MatMul", ["tiled_r", "tile_cols"], ["tiled"]),
        # Stamped copies inside the extent; background fills the rest of it.
        onnx.helper.make_node("Mul", ["stamp_mask", "extent"], ["paint_mask"]),
        onnx.helper.make_node("Mul", ["tiled", "paint_mask"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["extent", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "kronecker_count_tiling", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> KroneckerCountTilingResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = KroneckerCountTilingResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_kronecker_count_tiling_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return KroneckerCountTilingResult(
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
    run_dir = args.work_dir / f"kronecker_count_tiling_{timestamp}"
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
