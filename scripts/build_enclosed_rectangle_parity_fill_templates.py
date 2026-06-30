#!/usr/bin/env python3
"""Enclosed-rectangle parity-fill ONNX templates.

Rule family: rectangular rings of one color enclose solid rectangular
interiors. Each interior is filled with one color if it is a square of odd
side length and with another color otherwise. Interiors are found by
flooding the empty cells from the active-grid border (25 synchronous rounds;
local maximum needed is 10) - unreached empty cells are enclosed. Per-cell
interior width/height come from nearest-ring-barrier positions computed with
log-step (1,2,4,8,16) shift-Conv running maxima; the odd-square test is
relu(1-(w-h)^2) * Mod(w, 2).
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
ITERATIONS = 25
SHIFT_STEPS = (1, 2, 4, 8, 16)
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class ParityFillResult:
    task: int
    status: str
    ring_color: int | None = None
    odd_square_color: int | None = None
    other_color: int | None = None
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


def run_lengths(blocker30: np.ndarray, axis: int) -> np.ndarray:
    """Per-cell run length between blockers along axis (log-step semantics)."""
    work = blocker30.T if axis == 0 else blocker30
    idx = np.arange(30, dtype=np.float32)
    fwd = (idx + 1)[None, :] * work
    bwd = (30 - idx)[None, :] * work
    left = fwd.copy()
    right = bwd.copy()
    for step in SHIFT_STEPS:
        shifted = np.zeros_like(left)
        shifted[:, step:] = left[:, :-step]
        left = np.maximum(left, shifted)
        shifted = np.zeros_like(right)
        shifted[:, :-step] = right[:, step:]
        right = np.maximum(right, shifted)
    length = 30 - left - right
    return length.T if axis == 0 else length


def enclosed_and_dims(grid: np.ndarray, ring_color: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = grid.shape
    empty = (grid == 0).astype(np.float32)
    seed = empty.copy()
    seed[1:-1, 1:-1] = 0.0
    outside = sync_flood(seed, empty)
    enclosed = empty * (1.0 - outside)
    blocker30 = np.ones((30, 30), dtype=np.float32)
    blocker30[:height, :width] = grid == ring_color
    w = run_lengths(blocker30, 1)[:height, :width]
    h = run_lengths(blocker30, 0)[:height, :width]
    return enclosed, w, h


def predict(grid: np.ndarray, ring_color: int, odd_square_color: int, other_color: int) -> np.ndarray:
    enclosed, w, h = enclosed_and_dims(grid, ring_color)
    cond = (w == h) & (w % 2 == 1)
    out = grid.copy()
    out[(enclosed == 1) & cond] = odd_square_color
    out[(enclosed == 1) & ~cond] = other_color
    return out


def detect_rule(examples: list[dict]) -> tuple[tuple[int, int, int] | None, str]:
    input_colors = sorted({v for ex in examples for row in ex["input"] for v in row} - {0})
    for ring_color in input_colors:
        odd_vals: set[int] = set()
        other_vals: set[int] = set()
        ok = True
        for ex in examples:
            grid, expected = np.array(ex["input"]), np.array(ex["output"])
            if grid.shape != expected.shape:
                return None, "input/output shapes differ"
            enclosed, w, h = enclosed_and_dims(grid, ring_color)
            cond = (w == h) & (w % 2 == 1)
            odd_vals |= set(expected[(enclosed == 1) & cond].tolist())
            other_vals |= set(expected[(enclosed == 1) & ~cond].tolist())
        if len(odd_vals) != 1 or len(other_vals) != 1:
            continue
        odd_square_color, other_color = odd_vals.pop(), other_vals.pop()
        if 0 in (odd_square_color, other_color) or odd_square_color == other_color:
            continue
        for ex in examples:
            grid, expected = np.array(ex["input"]), np.array(ex["output"])
            if not np.array_equal(predict(grid, ring_color, odd_square_color, other_color), expected):
                ok = False
                break
        if ok:
            return (ring_color, odd_square_color, other_color), ""
    return None, "no ring/parity color assignment matches"


def shift_conv(src: str, dst: str, axis: int, step: int, forward: bool) -> tuple[onnx.NodeProto, onnx.TensorProto]:
    """Conv that shifts a (1,1,30,30) map by `step` cells along `axis`.

    forward=True moves values toward larger indices (output reads index-step).
    """
    if axis == 3:
        kshape = [1, step + 1]
        pads = [0, step, 0, 0] if forward else [0, 0, 0, step]
    else:
        kshape = [step + 1, 1]
        pads = [step, 0, 0, 0] if forward else [0, 0, step, 0]
    kernel = np.zeros((1, 1, *kshape), dtype=np.float32)
    if forward:
        kernel[0, 0, 0, 0] = 1.0
    else:
        kernel[0, 0, -1, -1] = 1.0
    weight = numpy_helper.from_array(kernel, name=f"W_{dst}")
    node = onnx.helper.make_node("Conv", [src, f"W_{dst}"], [dst], kernel_shape=kshape, pads=pads)
    return node, weight


def prefix_max_nodes(prefix: str, src: str, axis: int, forward: bool) -> tuple[list, list, str]:
    """Running max along axis via log-step shift convs. Returns final name."""
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    current = src
    for step in SHIFT_STEPS:
        shifted = f"{prefix}_s{step}"
        node, weight = shift_conv(current, shifted, axis, step, forward)
        nodes.append(node)
        initializers.append(weight)
        merged = f"{prefix}_m{step}"
        nodes.append(onnx.helper.make_node("Max", [current, shifted], [merged]))
        current = merged
    return nodes, initializers, current


def run_length_nodes(prefix: str, blocker: str, axis: int) -> tuple[list, list, str]:
    """Per-cell run length between blocker cells along axis -> `{prefix}_len`."""
    iota_name = "iota_c" if axis == 3 else "iota_r"
    nodes = [
        onnx.helper.make_node("Mul", [blocker, f"{iota_name}_p1"], [f"{prefix}_fwd"]),
        onnx.helper.make_node("Mul", [blocker, f"{iota_name}_rev"], [f"{prefix}_bwd"]),
    ]
    initializers: list[onnx.TensorProto] = []
    fnodes, finit, fname = prefix_max_nodes(f"{prefix}_L", f"{prefix}_fwd", axis, True)
    bnodes, binit, bname = prefix_max_nodes(f"{prefix}_R", f"{prefix}_bwd", axis, False)
    nodes += fnodes + bnodes
    initializers += finit + binit
    nodes += [
        onnx.helper.make_node("Sub", ["thirty", fname], [f"{prefix}_partial"]),
        onnx.helper.make_node("Sub", [f"{prefix}_partial", bname], [f"{prefix}_len"]),
    ]
    return nodes, initializers, f"{prefix}_len"


def make_parity_fill_model(ring_color: int, odd_square_color: int, other_color: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    empty_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    empty_sel[0, 0, 0, 0] = 1.0
    ring_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    ring_sel[0, ring_color, 0, 0] = 1.0
    cross = np.zeros((1, 1, 3, 3), dtype=np.float32)
    cross[0, 0, 0, 1] = cross[0, 0, 1, 0] = cross[0, 0, 1, 2] = cross[0, 0, 2, 1] = 1.0
    flood_kernel = cross.copy()
    flood_kernel[0, 0, 1, 1] = 1.0
    # delta applied to [fill_odd, enclosed]: ch odd: +fill_odd;
    # ch other: enclosed - fill_odd; ch 0: -enclosed.
    delta_w = np.zeros((CHANNELS, 2, 1, 1), dtype=np.float32)
    delta_w[odd_square_color, 0, 0, 0] += 1.0
    delta_w[other_color, 0, 0, 0] += -1.0
    delta_w[other_color, 1, 0, 0] += 1.0
    delta_w[0, 1, 0, 0] += -1.0
    iota = np.arange(30, dtype=np.float32)
    initializers = [
        numpy_helper.from_array(empty_sel, name="W_empty"),
        numpy_helper.from_array(ring_sel, name="W_ring"),
        numpy_helper.from_array(cross, name="W_cross"),
        numpy_helper.from_array(flood_kernel, name="W_flood"),
        numpy_helper.from_array(delta_w, name="W_delta"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
        numpy_helper.from_array(np.asarray(30.0, dtype=np.float32), name="thirty"),
        numpy_helper.from_array(np.asarray(2, dtype=np.int64), name="two_i"),
        numpy_helper.from_array((iota + 1).reshape(1, 1, 1, WIDTH), name="iota_c_p1"),
        numpy_helper.from_array((30 - iota).reshape(1, 1, 1, WIDTH), name="iota_c_rev"),
        numpy_helper.from_array((iota + 1).reshape(1, 1, HEIGHT, 1), name="iota_r_p1"),
        numpy_helper.from_array((30 - iota).reshape(1, 1, HEIGHT, 1), name="iota_r_rev"),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_empty"], ["empty"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Conv", ["input", "W_ring"], ["ring"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Border-empty seeds, then flood the outside region.
        onnx.helper.make_node("Conv", ["present", "W_cross"], ["nbr_cnt"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Sub", ["four", "nbr_cnt"], ["bnd_raw"]),
        onnx.helper.make_node("Relu", ["bnd_raw"], ["bnd_pos"]),
        onnx.helper.make_node("Mul", ["empty", "bnd_pos"], ["seed_raw"]),
        onnx.helper.make_node("Min", ["empty", "seed_raw"], ["out_0"]),
    ]
    previous = "out_0"
    for idx in range(1, ITERATIONS + 1):
        nodes += [
            onnx.helper.make_node(
                "Conv", [previous, "W_flood"], [f"out_raw_{idx}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
            ),
            onnx.helper.make_node("Min", ["empty", f"out_raw_{idx}"], [f"out_{idx}"]),
        ]
        previous = f"out_{idx}"
    nodes += [
        onnx.helper.make_node("Sub", ["empty", previous], ["enclosed"]),
        # Barriers: ring cells plus padding outside the active grid.
        onnx.helper.make_node("Sub", ["one", "present"], ["absent"]),
        onnx.helper.make_node("Add", ["ring", "absent"], ["blocker_raw"]),
        onnx.helper.make_node("Clip", ["blocker_raw"], ["blocker"], min=0.0, max=1.0),
    ]
    wnodes, winit, w_name = run_length_nodes("w", "blocker", 3)
    hnodes, hinit, h_name = run_length_nodes("h", "blocker", 2)
    nodes += wnodes + hnodes
    initializers += winit + hinit
    nodes += [
        # Odd square condition: relu(1-(w-h)^2) * (w mod 2).
        onnx.helper.make_node("Sub", [w_name, h_name], ["wh_diff"]),
        onnx.helper.make_node("Mul", ["wh_diff", "wh_diff"], ["wh_diff2"]),
        onnx.helper.make_node("Sub", ["one", "wh_diff2"], ["square_raw"]),
        onnx.helper.make_node("Relu", ["square_raw"], ["square"]),
        onnx.helper.make_node("Cast", [w_name], ["w_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Mod", ["w_i", "two_i"], ["par_i"]),
        onnx.helper.make_node("Cast", ["par_i"], ["par"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Mul", ["square", "par"], ["cond"]),
        onnx.helper.make_node("Mul", ["enclosed", "cond"], ["fill_odd"]),
        onnx.helper.make_node("Concat", ["fill_odd", "enclosed"], ["fills"], axis=1),
        onnx.helper.make_node("Conv", ["fills", "W_delta"], ["delta"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Add", ["input", "delta"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "enclosed_rectangle_parity_fill", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> ParityFillResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = ParityFillResult(task=task_num, status="unsolved", examples=len(examples))
    detected, reason = detect_rule(examples)
    if detected is None:
        result.reason = reason
        return result
    ring_color, odd_square_color, other_color = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_parity_fill_model(ring_color, odd_square_color, other_color), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return ParityFillResult(
        task=task_num,
        status="solved",
        ring_color=ring_color,
        odd_square_color=odd_square_color,
        other_color=other_color,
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
    run_dir = args.work_dir / f"enclosed_rectangle_parity_fill_{timestamp}"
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
                f"ring={result.ring_color} odd_square={result.odd_square_color} other={result.other_color} "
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
