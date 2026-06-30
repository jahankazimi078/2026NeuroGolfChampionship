#!/usr/bin/env python3
"""Lattice 3x3 zone-coloring ONNX templates.

Rule family (task055-style): two full rows and two full columns of color 8
split the grid into 3x3 panels; panels are recolored by position (top-mid 2,
left-mid 4, center 6, right-mid 3, bottom-mid 1, corners 0) and the 8-lines
stay. Line positions are detected inside the graph (row/col 8-counts equal to
the active width/height), so the model generalizes to any line placement.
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
LINE_COLOR = 8
ZONE_TABLE = ((0, 2, 0), (4, 6, 3), (0, 1, 0))


@dataclass
class LatticeZonesResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    height, width = grid.shape
    linerows = np.where(((grid == LINE_COLOR).sum(axis=1)) == width)[0]
    linecols = np.where(((grid == LINE_COLOR).sum(axis=0)) == height)[0]
    if len(linerows) != 2 or len(linecols) != 2:
        return None
    out = np.zeros_like(grid)
    rz = np.array([(linerows < i).sum() for i in range(height)])
    cz = np.array([(linecols < j).sum() for j in range(width)])
    for i in range(height):
        for j in range(width):
            out[i, j] = ZONE_TABLE[rz[i]][cz[j]]
    out[linerows, :] = LINE_COLOR
    out[:, linecols] = LINE_COLOR
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not a 2x2 line lattice of color 8"
        if not np.array_equal(pred, o):
            return "output is not the 3x3 zone coloring"
    return None


def make_lattice_zones_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    tri_lt = np.tril(np.ones((HEIGHT, HEIGHT), dtype=np.float32), k=-1)  # [i, k] = 1 iff k < i
    initializers = [
        numpy_helper.from_array(tri_lt, name="tri_lt"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(float(LINE_COLOR), dtype=np.float32), name="line_color"),
        numpy_helper.from_array(np.arange(CHANNELS, dtype=np.float32).reshape(1, CHANNELS, 1, 1), name="iota_ch"),
        numpy_helper.from_array(np.asarray([LINE_COLOR], dtype=np.int64), name="ch8_start"),
        numpy_helper.from_array(np.asarray([LINE_COLOR + 1], dtype=np.int64), name="ch8_end"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="axis1"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Active grid extents.
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        # Full rows/cols of the line color.
        onnx.helper.make_node("Slice", ["input", "ch8_start", "ch8_end", "axis1"], ["x8"]),
        onnx.helper.make_node("ReduceSum", ["x8"], ["rowcnt8"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["rowcnt8", "grid_w"], ["rline_d"]),
        onnx.helper.make_node("Mul", ["rline_d", "rline_d"], ["rline_d2"]),
        onnx.helper.make_node("Sub", ["one", "rline_d2"], ["rline_raw"]),
        onnx.helper.make_node("Relu", ["rline_raw"], ["is_linerow"]),
        onnx.helper.make_node("ReduceSum", ["x8"], ["colcnt8"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["colcnt8", "grid_h"], ["cline_d"]),
        onnx.helper.make_node("Mul", ["cline_d", "cline_d"], ["cline_d2"]),
        onnx.helper.make_node("Sub", ["one", "cline_d2"], ["cline_raw"]),
        onnx.helper.make_node("Relu", ["cline_raw"], ["is_linecol"]),
        # Zone index = number of lines strictly before this row/col.
        onnx.helper.make_node("MatMul", ["tri_lt", "is_linerow"], ["rowzone"]),
        onnx.helper.make_node("Transpose", ["is_linecol"], ["is_linecol_t"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("MatMul", ["tri_lt", "is_linecol_t"], ["colzone_t"]),
        onnx.helper.make_node("Transpose", ["colzone_t"], ["colzone"], perm=[0, 1, 3, 2]),
    ]
    # Zone one-hots (rows 30x1, cols 1x30).
    for axis, zone in (("r", "rowzone"), ("c", "colzone")):
        for k in range(3):
            kname = f"k{k}"
            nodes += [
                onnx.helper.make_node("Sub", [zone, kname], [f"{axis}z{k}_d"]),
                onnx.helper.make_node("Mul", [f"{axis}z{k}_d", f"{axis}z{k}_d"], [f"{axis}z{k}_d2"]),
                onnx.helper.make_node("Sub", ["one", f"{axis}z{k}_d2"], [f"{axis}z{k}_raw"]),
                onnx.helper.make_node("Relu", [f"{axis}z{k}_raw"], [f"{axis}z{k}"]),
            ]
    for k in range(3):
        initializers.append(numpy_helper.from_array(np.asarray(float(k), dtype=np.float32), name=f"k{k}"))
    # Color-code plane from the zone table.
    code_terms = []
    for rz in range(3):
        for cz in range(3):
            color = ZONE_TABLE[rz][cz]
            if color == 0:
                continue
            term = f"panel_{rz}{cz}"
            nodes.append(onnx.helper.make_node("Mul", [f"rz{rz}", f"cz{cz}"], [f"{term}_m"]))
            nodes.append(onnx.helper.make_node("Mul", [f"{term}_m", f"col_{rz}{cz}"], [term]))
            initializers.append(
                numpy_helper.from_array(np.asarray(float(color), dtype=np.float32), name=f"col_{rz}{cz}")
            )
            code_terms.append(term)
    acc = code_terms[0]
    for idx, term in enumerate(code_terms[1:], 1):
        nxt = f"code_acc{idx}"
        nodes.append(onnx.helper.make_node("Add", [acc, term], [nxt]))
        acc = nxt
    nodes += [
        # Lines overwrite panels with the line color.
        onnx.helper.make_node("Add", ["is_linerow", "is_linecol"], ["line_raw"]),
        onnx.helper.make_node("Clip", ["line_raw"], ["linemask"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "linemask"], ["notline"]),
        onnx.helper.make_node("Mul", [acc, "notline"], ["code_panels"]),
        onnx.helper.make_node("Mul", ["linemask", "line_color"], ["code_lines"]),
        onnx.helper.make_node("Add", ["code_panels", "code_lines"], ["code"]),
        # One-hot the code plane into channels and clip to the active grid.
        onnx.helper.make_node("Sub", ["code", "iota_ch"], ["oh_d"]),
        onnx.helper.make_node("Mul", ["oh_d", "oh_d"], ["oh_d2"]),
        onnx.helper.make_node("Sub", ["one", "oh_d2"], ["oh_raw"]),
        onnx.helper.make_node("Relu", ["oh_raw"], ["onehot"]),
        onnx.helper.make_node("Mul", ["onehot", "present"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "lattice_zones", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> LatticeZonesResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = LatticeZonesResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_lattice_zones_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return LatticeZonesResult(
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
    run_dir = args.work_dir / f"lattice_zones_{timestamp}"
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
