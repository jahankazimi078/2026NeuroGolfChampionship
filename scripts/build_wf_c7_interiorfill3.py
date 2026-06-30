#!/usr/bin/env python3
"""Hollow-rectangle interior fill (task338-style).

Rule: every closed (non-background) outline encloses a region of background
cells. Those enclosed (interior) background cells become color 3; everything
else (the outline itself and all reachable background) becomes 0.

Generalizing: seed a 4-connected flood at the background cells on the active
grid's border, flood through all background cells; any background cell NOT
reached by the flood is interior and is painted color 3. The model is purely
structural (no memorized positions), so it generalizes to any grid.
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
FILL_COLOR = 3
ITERATIONS = 30


@dataclass
class Result:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def sync_flood(seed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    flood = np.minimum(seed, mask)
    while True:
        grown = flood.copy()
        grown[1:, :] = np.maximum(grown[1:, :], flood[:-1, :])
        grown[:-1, :] = np.maximum(grown[:-1, :], flood[1:, :])
        grown[:, 1:] = np.maximum(grown[:, 1:], flood[:, :-1])
        grown[:, :-1] = np.maximum(grown[:, :-1], flood[:, 1:])
        grown = np.minimum(grown, mask)
        if np.array_equal(grown, flood):
            return flood
        flood = grown


def predict(grid: np.ndarray) -> np.ndarray:
    h, w = grid.shape
    empty = (grid == 0).astype(np.float32)
    seed = np.zeros_like(empty)
    seed[0, :] = empty[0, :]
    seed[-1, :] = empty[-1, :]
    seed[:, 0] = empty[:, 0]
    seed[:, -1] = empty[:, -1]
    reached = sync_flood(seed, empty)
    interior = (empty > 0.5) & (reached < 0.5)
    out = np.zeros_like(grid)
    out[interior] = FILL_COLOR
    return out


def detect_rule(examples: list[dict]) -> str | None:
    saw_interior = False
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        if not np.array_equal(predict(i), o):
            return "not an interior-fill instance"
        if (o == FILL_COLOR).any():
            saw_interior = True
    if not saw_interior:
        return "no interior fill present in any example"
    return None


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    empty_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    empty_sel[0, 0, 0, 0] = 1.0  # channel-0 == background == empty
    flood_kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    flood_kernel[0, 0, 0, 1] = flood_kernel[0, 0, 1, 0] = 1.0
    flood_kernel[0, 0, 1, 2] = flood_kernel[0, 0, 2, 1] = flood_kernel[0, 0, 1, 1] = 1.0
    cross = np.zeros((1, 1, 3, 3), dtype=np.float32)
    cross[0, 0, 0, 1] = cross[0, 0, 1, 0] = cross[0, 0, 1, 2] = cross[0, 0, 2, 1] = 1.0
    # Final map from [present, interior] -> one-hot output.
    # interior = empty AND NOT reached (computed below as empty - reached).
    #   channel FILL_COLOR := interior
    #   channel 0          := present - interior  (active cells that are not interior fill)
    # Pad cells have present==0 and interior==0 -> all channels 0 (correct).
    fill_w = np.zeros((CHANNELS, 2, 1, 1), dtype=np.float32)
    fill_w[FILL_COLOR, 1, 0, 0] = 1.0   # +interior
    fill_w[0, 0, 0, 0] = 1.0            # +present
    fill_w[0, 1, 0, 0] = -1.0           # -interior

    initializers = [
        numpy_helper.from_array(empty_sel, name="W_empty"),
        numpy_helper.from_array(flood_kernel, name="W_flood"),
        numpy_helper.from_array(cross, name="W_cross"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
        numpy_helper.from_array(fill_w, name="W_fill"),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_empty"], ["empty"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Conv", ["present", "W_cross"], ["nbr_cnt"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Sub", ["four", "nbr_cnt"], ["bnd_raw"]),
        onnx.helper.make_node("Relu", ["bnd_raw"], ["bnd_pos"]),
        onnx.helper.make_node("Mul", ["empty", "bnd_pos"], ["seed_raw"]),
        onnx.helper.make_node("Min", ["empty", "seed_raw"], ["flood_0"]),
    ]
    previous = "flood_0"
    for idx in range(1, ITERATIONS + 1):
        nodes += [
            onnx.helper.make_node(
                "Conv", [previous, "W_flood"], [f"flood_raw_{idx}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
            ),
            onnx.helper.make_node("Min", ["empty", f"flood_raw_{idx}"], [f"flood_{idx}"]),
        ]
        previous = f"flood_{idx}"
    nodes += [
        onnx.helper.make_node("Sub", ["empty", previous], ["interior"]),
        onnx.helper.make_node("Concat", ["present", "interior"], ["fill_pair"], axis=1),
        onnx.helper.make_node("Conv", ["fill_pair", "W_fill"], ["output"], kernel_shape=[1, 1]),
    ]
    graph = onnx.helper.make_graph(nodes, "interior_fill3", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> Result:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = Result(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return Result(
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
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "wf_c7_interiorfill3")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    model_dir = args.out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [p for p in task_paths if p.name in wanted]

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

    metrics_path = args.out_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    solved = [r for r in results if r.status == "solved"]
    print(json.dumps({"solved": len(solved), "points": sum(r.estimated_points or 0 for r in solved)}))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
