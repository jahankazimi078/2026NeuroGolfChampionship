#!/usr/bin/env python3
"""Center-attach ONNX templates: aligned dots collapse next to a paired center.

Rule family: the task fixes color pairs (dot color -> center color). Each
example has at most one center cell per center color; every dot of the paired
color is row- or column-aligned with it and moves to the cell adjacent to the
center on the dot's side. The center positions are recovered inside the graph
from projections and the placements use exact one-hot arithmetic, so the
model generalizes to arbitrary positions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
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
class CenterAttachResult:
    task: int
    status: str
    pairs: dict = field(default_factory=dict)
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray, pairs: dict[int, int]) -> np.ndarray | None:
    colors = set(int(c) for c in np.unique(grid[grid != 0]))
    if colors - set(pairs) - set(pairs.values()):
        return None
    pred = np.zeros_like(grid)
    for dot, ctr in pairs.items():
        if dot not in colors and ctr not in colors:
            continue
        cpos = np.argwhere(grid == ctr)
        if len(cpos) != 1:
            return None
        r0, c0 = cpos[0]
        pred[r0, c0] = ctr
        for r, c in np.argwhere(grid == dot):
            if r == r0 and c != c0:
                pred[r, c0 - 1 if c < c0 else c0 + 1] = dot
            elif c == c0 and r != r0:
                pred[r0 - 1 if r < r0 else r0 + 1, c] = dot
            else:
                return None
    return pred


def detect_pairs(examples: list[dict]) -> dict[int, int] | str:
    dot_colors: set[int] = set()
    center_colors: set[int] = set()
    for ex in examples:
        grid = np.array(ex["input"])
        colors, counts = np.unique(grid[grid != 0], return_counts=True)
        for c, n in zip(colors, counts):
            if n > 1:
                dot_colors.add(int(c))
            else:
                center_colors.add(int(c))
    center_colors -= dot_colors
    pairs: dict[int, int] = {}
    for dot in sorted(dot_colors):
        candidates = []
        for ctr in sorted(center_colors):
            consistent = True
            for ex in examples:
                grid = np.array(ex["input"])
                dots = np.argwhere(grid == dot)
                if not len(dots):
                    continue
                cpos = np.argwhere(grid == ctr)
                if len(cpos) != 1:
                    consistent = False
                    break
                r0, c0 = cpos[0]
                if not all((r == r0) != (c == c0) for r, c in dots):
                    consistent = False
                    break
            if consistent:
                candidates.append(ctr)
        if len(candidates) != 1:
            return f"dot color {dot} has {len(candidates)} candidate centers"
        pairs[dot] = candidates[0]
    if not pairs:
        return "no dot/center pairs found"
    if len(set(pairs.values())) != len(pairs):
        return "two dot colors share a center"
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i, pairs)
        if pred is None or not np.array_equal(pred, o):
            return "output is not a center-attach move"
    return pairs


def pair_nodes(idx: int, dot: int, ctr: int) -> tuple[list[onnx.NodeProto], list[str]]:
    p = f"p{idx}"
    nodes = [
        onnx.helper.make_node("Gather", ["input", f"{p}_ctr_idx"], [f"{p}_ctr"], axis=1),
        onnx.helper.make_node("Gather", ["input", f"{p}_dot_idx"], [f"{p}_dots"], axis=1),
        onnx.helper.make_node("ReduceSum", [f"{p}_ctr"], [f"{p}_has"], keepdims=1),
        # Center coordinates from projections.
        onnx.helper.make_node("ReduceSum", [f"{p}_ctr"], [f"{p}_rprof"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceSum", [f"{p}_ctr"], [f"{p}_cprof"], axes=[2], keepdims=1),
        onnx.helper.make_node("Mul", [f"{p}_rprof", "iota_r"], [f"{p}_rw"]),
        onnx.helper.make_node("ReduceSum", [f"{p}_rw"], [f"{p}_r0"], keepdims=1),
        onnx.helper.make_node("Mul", [f"{p}_cprof", "iota_c"], [f"{p}_cw"]),
        onnx.helper.make_node("ReduceSum", [f"{p}_cw"], [f"{p}_c0"], keepdims=1),
        # One-hot row/column of the center and its four adjacent positions.
        onnx.helper.make_node("Sub", ["iota_r", f"{p}_r0"], [f"{p}_roff"]),
        onnx.helper.make_node("Sub", ["iota_c", f"{p}_c0"], [f"{p}_coff"]),
        onnx.helper.make_node("Mul", [f"{p}_roff", f"{p}_roff"], [f"{p}_rsq"]),
        onnx.helper.make_node("Sub", ["one", f"{p}_rsq"], [f"{p}_rhot_raw"]),
        onnx.helper.make_node("Relu", [f"{p}_rhot_raw"], [f"{p}_rhot"]),
        onnx.helper.make_node("Mul", [f"{p}_coff", f"{p}_coff"], [f"{p}_csq"]),
        onnx.helper.make_node("Sub", ["one", f"{p}_csq"], [f"{p}_chot_raw"]),
        onnx.helper.make_node("Relu", [f"{p}_chot_raw"], [f"{p}_chot"]),
    ]
    placements = []
    # (name, along-axis iota offset target, side mask sign)
    for side, axis_off, before in (
        ("L", "c", True), ("R", "c", False), ("U", "r", True), ("D", "r", False),
    ):
        if axis_off == "c":
            row_gate, off, hot_other = f"{p}_rhot", f"{p}_coff", f"{p}_rhot"
            side_raw = f"{p}_c0_minus" if before else f"{p}_c0_plus"
        else:
            row_gate, off, hot_other = f"{p}_chot", f"{p}_roff", f"{p}_chot"
            side_raw = f"{p}_r0_minus" if before else f"{p}_r0_plus"
        s = f"{p}_{side}"
        if axis_off == "c":
            # Dots on the center row, strictly left/right of the center.
            side_mask_nodes = [
                onnx.helper.make_node(
                    "Sub",
                    ["zero", f"{p}_coff"] if before else [f"{p}_coff", "zero"],
                    [f"{s}_sgn"],
                ),
                onnx.helper.make_node("Clip", [f"{s}_sgn"], [f"{s}_side"], min=0.0, max=1.0),
                onnx.helper.make_node("Mul", [f"{p}_dots", f"{p}_rhot"], [f"{s}_row_dots"]),
                onnx.helper.make_node("Mul", [f"{s}_row_dots", f"{s}_side"], [f"{s}_dots"]),
                onnx.helper.make_node("ReduceSum", [f"{s}_dots"], [f"{s}_any_raw"], keepdims=1),
                onnx.helper.make_node("Clip", [f"{s}_any_raw"], [f"{s}_any"], min=0.0, max=1.0),
                # Target cell: (r0, c0 -/+ 1).
                onnx.helper.make_node(
                    "Add" if before else "Sub", [f"{p}_coff", "one"], [f"{s}_toff"]),
                onnx.helper.make_node("Mul", [f"{s}_toff", f"{s}_toff"], [f"{s}_tsq"]),
                onnx.helper.make_node("Sub", ["one", f"{s}_tsq"], [f"{s}_thot_raw"]),
                onnx.helper.make_node("Relu", [f"{s}_thot_raw"], [f"{s}_thot"]),
                onnx.helper.make_node("Mul", [f"{s}_thot", f"{p}_rhot"], [f"{s}_cell"]),
                onnx.helper.make_node("Mul", [f"{s}_cell", f"{s}_any"], [f"{s}_place"]),
            ]
        else:
            side_mask_nodes = [
                onnx.helper.make_node(
                    "Sub",
                    ["zero", f"{p}_roff"] if before else [f"{p}_roff", "zero"],
                    [f"{s}_sgn"],
                ),
                onnx.helper.make_node("Clip", [f"{s}_sgn"], [f"{s}_side"], min=0.0, max=1.0),
                onnx.helper.make_node("Mul", [f"{p}_dots", f"{p}_chot"], [f"{s}_col_dots"]),
                onnx.helper.make_node("Mul", [f"{s}_col_dots", f"{s}_side"], [f"{s}_dots"]),
                onnx.helper.make_node("ReduceSum", [f"{s}_dots"], [f"{s}_any_raw"], keepdims=1),
                onnx.helper.make_node("Clip", [f"{s}_any_raw"], [f"{s}_any"], min=0.0, max=1.0),
                onnx.helper.make_node(
                    "Add" if before else "Sub", [f"{p}_roff", "one"], [f"{s}_toff"]),
                onnx.helper.make_node("Mul", [f"{s}_toff", f"{s}_toff"], [f"{s}_tsq"]),
                onnx.helper.make_node("Sub", ["one", f"{s}_tsq"], [f"{s}_thot_raw"]),
                onnx.helper.make_node("Relu", [f"{s}_thot_raw"], [f"{s}_thot"]),
                onnx.helper.make_node("Mul", [f"{s}_thot", f"{p}_chot"], [f"{s}_cell"]),
                onnx.helper.make_node("Mul", [f"{s}_cell", f"{s}_any"], [f"{s}_place"]),
            ]
        nodes += side_mask_nodes
        placements.append(f"{s}_place")
    nodes += [
        onnx.helper.make_node("Add", [placements[0], placements[1]], [f"{p}_lr"]),
        onnx.helper.make_node("Add", [placements[2], placements[3]], [f"{p}_ud"]),
        onnx.helper.make_node("Add", [f"{p}_lr", f"{p}_ud"], [f"{p}_place_raw"]),
        onnx.helper.make_node("Mul", [f"{p}_place_raw", f"{p}_has"], [f"{p}_place"]),
        # Channel contributions: moved dots plus the kept center cell.
        onnx.helper.make_node("Mul", [f"{p}_place", f"{p}_dot_onehot"], [f"{p}_dot_chan"]),
        onnx.helper.make_node("Mul", [f"{p}_ctr", f"{p}_ctr_onehot"], [f"{p}_ctr_chan"]),
        onnx.helper.make_node("Add", [f"{p}_dot_chan", f"{p}_ctr_chan"], [f"{p}_fg"]),
    ]
    return nodes, [f"{p}_fg"]


def make_center_attach_model(pairs: dict[int, int]) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name="zero"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
    ]
    fg_terms = []
    for idx, (dot, ctr) in enumerate(sorted(pairs.items())):
        dot_onehot = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
        dot_onehot[0, dot, 0, 0] = 1.0
        ctr_onehot = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
        ctr_onehot[0, ctr, 0, 0] = 1.0
        initializers += [
            numpy_helper.from_array(np.asarray([ctr], dtype=np.int64), name=f"p{idx}_ctr_idx"),
            numpy_helper.from_array(np.asarray([dot], dtype=np.int64), name=f"p{idx}_dot_idx"),
            numpy_helper.from_array(dot_onehot, name=f"p{idx}_dot_onehot"),
            numpy_helper.from_array(ctr_onehot, name=f"p{idx}_ctr_onehot"),
        ]
        pn, terms = pair_nodes(idx, dot, ctr)
        nodes += pn
        fg_terms += terms
    while len(fg_terms) > 1:
        a, b = fg_terms[0], fg_terms[1]
        merged = f"merge_{a}_{b}"
        nodes.append(onnx.helper.make_node("Add", [a, b], [merged]))
        fg_terms = [merged] + fg_terms[2:]
    fg = fg_terms[0]
    nodes += [
        onnx.helper.make_node("ReduceSum", [fg], ["fg_any"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", [fg, "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "center_attach", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> CenterAttachResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = CenterAttachResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_pairs(examples)
    if isinstance(detected, str):
        result.reason = detected
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_center_attach_model(detected), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return CenterAttachResult(
        task=task_num,
        status="solved",
        pairs={str(k): v for k, v in detected.items()},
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
    run_dir = args.work_dir / f"center_attach_{timestamp}"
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
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved pairs={result.pairs} "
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
