#!/usr/bin/env python3
"""Wallpaper-inpaint ONNX templates: restore 9-occluded cells from mirror symmetry.

Rule family (task074): 30x30 grids hold a wallpaper pattern (colors 0-8) that is
symmetric under the column mirror c -> 31-c, the row mirror r -> 31-r, and the
main transpose, but is occluded by blocks of 9s. Every 9-cell is replaced by the
value at any consistent mirror image (iterating for doubly-occluded cells).
All three symmetries were verified valid on the known cells of all 267 examples,
and all available donors agree, so the fill collapses to a monotone max
iteration on a shifted code plane V (unknown -> 0, color c -> c+1):
  V <- max(V, V @ M31, M31 @ V, V^T)
where M31[i, j] = 1 iff i + j == 31 (out-of-range mirror images contribute 0 and
thus never donate). Two passes fill every cell; the model runs three for margin.
The final code plane is re-one-hotted exactly via relu(1 - (V - code_c)^2).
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
MIRROR_SUM = 31
NUM_PASSES = 3

# Code plane encoding: color c in 0..8 -> c+1, occluder color 9 -> 0 (unknown).
CODE_WEIGHTS = np.array([float(c + 1) for c in range(9)] + [0.0], dtype=np.float32)


def mirror_matrix() -> np.ndarray:
    m = np.zeros((WIDTH, WIDTH), dtype=np.float32)
    for i in range(WIDTH):
        j = MIRROR_SUM - i
        if 0 <= j < WIDTH:
            m[i, j] = 1.0
    return m


@dataclass
class WallpaperInpaintResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def inpaint(grid: np.ndarray) -> np.ndarray | None:
    """Numpy mirror of the ONNX graph: max-iterate the shifted code plane."""
    if grid.shape != (HEIGHT, WIDTH):
        return None
    known = grid != 9
    # All three hardcoded symmetries must agree on every known overlapping pair.
    m31 = mirror_matrix()
    code = np.where(known, grid + 1, 0).astype(np.float32)
    for mirrored in (code @ m31, m31 @ code, code.T):
        both = (code > 0) & (mirrored > 0)
        if not np.array_equal(code[both], mirrored[both]):
            return None
    v = code
    for _ in range(NUM_PASSES):
        v = np.maximum.reduce([v, v @ m31, m31 @ v, v.T])
    if not (v >= 1).all():
        return None  # some cell never received a donor
    return (v - 1).astype(int)


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != (HEIGHT, WIDTH) or o.shape != (HEIGHT, WIDTH):
            return "grid is not 30x30"
        if (o == 9).any():
            return "output still contains occluder color 9"
        known = i != 9
        if not np.array_equal(i[known], o[known]):
            return "known cells change between input and output"
        pred = inpaint(i)
        if pred is None:
            return "hardcoded mirror symmetries are invalid or fill is incomplete"
        if not np.array_equal(pred, o):
            return "output is not the mirror-symmetry inpaint"
    return None


def make_wallpaper_inpaint_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    initializers = [
        numpy_helper.from_array(mirror_matrix(), name="m31"),
        numpy_helper.from_array(CODE_WEIGHTS.reshape(1, CHANNELS, 1, 1), name="code_w"),
        numpy_helper.from_array(CODE_WEIGHTS.reshape(1, CHANNELS, 1, 1), name="code_iota"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        # Code plane V (1,1,30,30): color c -> c+1, occluder 9 -> 0.
        onnx.helper.make_node("Conv", ["input", "code_w"], ["v0"], kernel_shape=[1, 1]),
    ]
    for p in range(NUM_PASSES):
        src, dst = f"v{p}", f"v{p + 1}"
        nodes += [
            onnx.helper.make_node("MatMul", [src, "m31"], [f"vc{p}"]),
            onnx.helper.make_node("MatMul", ["m31", src], [f"vr{p}"]),
            onnx.helper.make_node("Transpose", [src], [f"vt{p}"], perm=[0, 1, 3, 2]),
            onnx.helper.make_node("Max", [src, f"vc{p}", f"vr{p}", f"vt{p}"], [dst]),
        ]
    nodes += [
        # Exact one-hot reconstruction: relu(1 - (V - code_c)^2).
        onnx.helper.make_node("Sub", [f"v{NUM_PASSES}", "code_iota"], ["diff"]),
        onnx.helper.make_node("Mul", ["diff", "diff"], ["diff_sq"]),
        onnx.helper.make_node("Sub", ["one", "diff_sq"], ["oh_raw"]),
        onnx.helper.make_node("Relu", ["oh_raw"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "wallpaper_inpaint", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> WallpaperInpaintResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = WallpaperInpaintResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_wallpaper_inpaint_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return WallpaperInpaintResult(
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
    run_dir = args.work_dir / f"wallpaper_inpaint_{timestamp}"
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
