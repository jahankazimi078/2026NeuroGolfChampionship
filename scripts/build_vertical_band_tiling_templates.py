#!/usr/bin/env python3
"""Vertical-band-tiling ONNX templates: tile a row band over the whole grid.

Rule family (task215): the input contains a single contiguous band of k
nonempty rows (a periodic wallpaper fragment); the output repeats that band
over the entire grid vertically with period k, anchored at the band:
out[r] = in[s + (r - s) mod k] where s is the first nonempty row. The band
location and period are computed inside the graph (projection ReduceMin/Max,
int64 Mod with a dynamic divisor whose Python-style sign handles rows above
the band), and the row gather is a computed permutation MatMul, so the model
generalizes to any band position, period, and grid size.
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
class VerticalBandTilingResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    nzrows = np.where((grid != 0).any(axis=1))[0]
    if len(nzrows) == 0:
        return None
    s, e = int(nzrows.min()), int(nzrows.max())
    if len(nzrows) != e - s + 1:
        return None
    k = e - s + 1
    out = np.zeros_like(grid)
    for r in range(grid.shape[0]):
        out[r] = grid[s + (r - s) % k]
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "no contiguous nonempty row band"
        if not np.array_equal(pred, o):
            return "output is not the band tiled vertically"
    return None


def make_vertical_band_tiling_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Nonempty-row band extremes s..e and period k = e - s + 1.
        onnx.helper.make_node("ReduceSum", ["marked"], ["rprof_raw"], axes=[1, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["rprof_raw"], ["rprof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["rprof", "iota_r"], ["rpos"]),
        onnx.helper.make_node("ReduceMax", ["rpos"], ["band_e"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "rprof"], ["rinv"]),
        onnx.helper.make_node("Mul", ["rinv", "big"], ["rpen"]),
        onnx.helper.make_node("Add", ["rpos", "rpen"], ["rmasked"]),
        onnx.helper.make_node("ReduceMin", ["rmasked"], ["band_s"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["band_e", "band_s"], ["band_span"]),
        onnx.helper.make_node("Add", ["band_span", "one"], ["band_k"]),
        # Source row per output row: src(r) = s + (r - s) mod k.
        onnx.helper.make_node("Sub", ["iota_r", "band_s"], ["off"]),
        onnx.helper.make_node("Cast", ["off"], ["off_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", ["band_k"], ["k_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Mod", ["off_i", "k_i"], ["mod_i"]),
        onnx.helper.make_node("Cast", ["mod_i"], ["mod_f"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Add", ["band_s", "mod_f"], ["src"]),
        # Row permutation matrix P[r, r'] = 1 iff r' == src(r).
        onnx.helper.make_node("Sub", ["iota_c", "src"], ["perm_d"]),
        onnx.helper.make_node("Mul", ["perm_d", "perm_d"], ["perm_dsq"]),
        onnx.helper.make_node("Sub", ["one", "perm_dsq"], ["perm_raw"]),
        onnx.helper.make_node("Relu", ["perm_raw"], ["perm"]),
        # Tile the band over all rows and crop to the active grid.
        onnx.helper.make_node("MatMul", ["perm", "input"], ["tiled"]),
        onnx.helper.make_node("Mul", ["tiled", "present"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "vertical_band_tiling", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> VerticalBandTilingResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = VerticalBandTilingResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_vertical_band_tiling_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return VerticalBandTilingResult(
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
    run_dir = args.work_dir / f"vertical_band_tiling_{timestamp}"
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
