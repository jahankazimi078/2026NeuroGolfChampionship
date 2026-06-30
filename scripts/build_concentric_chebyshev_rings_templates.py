#!/usr/bin/env python3
"""Concentric-Chebyshev-ring ONNX templates: three diagonal dots define rings.

Rule family (task137): the input holds exactly three dots of one color C,
equally spaced along a diagonal. The middle dot is the ring center and the
half-span s = (max_dot_row - min_dot_row) / 2 is the ring spacing. The output
paints C at every cell whose Chebyshev distance d = max(|i-cr|, |j-cc|) from
the center satisfies d mod s == 0 (concentric square outlines clipped at the
grid edges, center included); all other cells become background. The center,
spacing, and color are computed inside the graph (projection ReduceMin/Max,
int64 Mod with a dynamic divisor), so the model generalizes to any placement.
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
class ChebyshevRingResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    nz = np.argwhere(grid != 0)
    if len(nz) != 3:
        return None
    colors = {int(grid[r, c]) for r, c in nz}
    if len(colors) != 1:
        return None
    color = colors.pop()
    rows = sorted(int(r) for r in nz[:, 0])
    cols = sorted(int(c) for c in nz[:, 1])
    cr, cc = rows[1], cols[1]
    span_r = rows[2] - rows[0]
    span_c = cols[2] - cols[0]
    if span_r != span_c or span_r % 2 != 0 or span_r < 2:
        return None
    s = span_r // 2
    if rows != [cr - s, cr, cr + s] or cols != [cc - s, cc, cc + s]:
        return None
    h, w = grid.shape
    ii, jj = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    d = np.maximum(np.abs(ii - cr), np.abs(jj - cc))
    return np.where(d % s == 0, color, 0)


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not a three-dot equal-spaced diagonal instance"
        if not np.array_equal(pred, o):
            return "output is not concentric Chebyshev rings"
    return None


def make_chebyshev_ring_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(0.5, dtype=np.float32), name="half"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["marked"], ["dots"], axes=[1], keepdims=1),
        # Dot extremes along rows.
        onnx.helper.make_node("ReduceSum", ["dots"], ["rprof_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["rprof_raw"], ["rprof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["rprof", "iota_r"], ["rpos"]),
        onnx.helper.make_node("ReduceMax", ["rpos"], ["rmax"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "rprof"], ["rinv"]),
        onnx.helper.make_node("Mul", ["rinv", "big"], ["rpen"]),
        onnx.helper.make_node("Add", ["rpos", "rpen"], ["rmasked"]),
        onnx.helper.make_node("ReduceMin", ["rmasked"], ["rmin"], axes=[2], keepdims=1),
        # Dot extremes along cols.
        onnx.helper.make_node("ReduceSum", ["dots"], ["cprof_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["cprof_raw"], ["cprof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["cprof", "iota_c"], ["cpos"]),
        onnx.helper.make_node("ReduceMax", ["cpos"], ["cmax"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "cprof"], ["cinv"]),
        onnx.helper.make_node("Mul", ["cinv", "big"], ["cpen"]),
        onnx.helper.make_node("Add", ["cpos", "cpen"], ["cmasked"]),
        onnx.helper.make_node("ReduceMin", ["cmasked"], ["cmin"], axes=[3], keepdims=1),
        # Center (middle dot) and ring spacing.
        onnx.helper.make_node("Add", ["rmin", "rmax"], ["rsum"]),
        onnx.helper.make_node("Mul", ["rsum", "half"], ["cr"]),
        onnx.helper.make_node("Add", ["cmin", "cmax"], ["csum"]),
        onnx.helper.make_node("Mul", ["csum", "half"], ["cc"]),
        onnx.helper.make_node("Sub", ["rmax", "rmin"], ["rspan"]),
        onnx.helper.make_node("Mul", ["rspan", "half"], ["spacing"]),
        # Chebyshev distance from the center.
        onnx.helper.make_node("Sub", ["iota_r", "cr"], ["dr"]),
        onnx.helper.make_node("Neg", ["dr"], ["ndr"]),
        onnx.helper.make_node("Relu", ["dr"], ["dr_pos"]),
        onnx.helper.make_node("Relu", ["ndr"], ["dr_neg"]),
        onnx.helper.make_node("Add", ["dr_pos", "dr_neg"], ["abs_r"]),
        onnx.helper.make_node("Sub", ["iota_c", "cc"], ["dc"]),
        onnx.helper.make_node("Neg", ["dc"], ["ndc"]),
        onnx.helper.make_node("Relu", ["dc"], ["dc_pos"]),
        onnx.helper.make_node("Relu", ["ndc"], ["dc_neg"]),
        onnx.helper.make_node("Add", ["dc_pos", "dc_neg"], ["abs_c"]),
        onnx.helper.make_node("Max", ["abs_r", "abs_c"], ["cheb"]),
        # Ring mask: cheb mod spacing == 0.
        onnx.helper.make_node("Cast", ["cheb"], ["cheb_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", ["spacing"], ["spacing_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Mod", ["cheb_i", "spacing_i"], ["mod_i"]),
        onnx.helper.make_node("Cast", ["mod_i"], ["mod_f"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Mul", ["mod_f", "mod_f"], ["mod_sq"]),
        onnx.helper.make_node("Sub", ["one", "mod_sq"], ["ring_raw"]),
        onnx.helper.make_node("Relu", ["ring_raw"], ["ring"]),
        # Paint rings in the dot color, background elsewhere.
        onnx.helper.make_node("Mul", ["ring", "present"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["marked"], ["counts"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["counts"], ["flags"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["fg", "flags"], ["fg_ch"]),
        onnx.helper.make_node("Sub", ["present", "fg"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg_ch", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "concentric_chebyshev_rings", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> ChebyshevRingResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = ChebyshevRingResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_chebyshev_ring_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return ChebyshevRingResult(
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
    run_dir = args.work_dir / f"concentric_chebyshev_rings_{timestamp}"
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
