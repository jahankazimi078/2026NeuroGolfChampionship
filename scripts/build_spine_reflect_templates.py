#!/usr/bin/env python3
"""Spine-reflect ONNX templates: marker bars mirror across bracket spines.

Rule family (task154): two C-shaped color-2 brackets face each other, both
opening along the same axis. Each bracket has a spine - the full line of its
C, detected as the only lines containing a contiguous run of >= 3 bracket
cells. Every color-5 marker cell lies strictly outside the two spines and is
reflected across its nearer spine (coordinate -> 2*spine - coordinate); the
brackets stay put and the original marker cells clear. Spine positions,
orientation, and the dynamic reflection matrices relu(1 - (i + j - 2*s)^2)
are all computed inside the graph.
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
BRACKET_COLOR = 2
MARKER_COLOR = 5


@dataclass
class SpineReflectResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    H, W = grid.shape
    colors = set(grid.ravel()) - {0}
    if not colors <= {BRACKET_COLOR, MARKER_COLOR}:
        return None
    b = (grid == BRACKET_COLOR).astype(int)
    f = grid == MARKER_COLOR
    hrun = np.zeros_like(b)
    vrun = np.zeros_like(b)
    hrun[:, 1:-1] = b[:, :-2] & b[:, 1:-1] & b[:, 2:]
    vrun[1:-1, :] = b[:-2, :] & b[1:-1, :] & b[2:, :]
    spine_rows = np.where(hrun.sum(1) > 0)[0]
    spine_cols = np.where(vrun.sum(0) > 0)[0]
    if len(spine_rows) == 2 and len(spine_cols) == 0:
        axis, (s1, s2) = 0, spine_rows
    elif len(spine_cols) == 2 and len(spine_rows) == 0:
        axis, (s1, s2) = 1, spine_cols
    else:
        return None
    out = np.where(b > 0, BRACKET_COLOR, 0)
    for r, c in np.argwhere(f):
        coord = r if axis == 0 else c
        if coord < s1:
            s = s1
        elif coord > s2:
            s = s2
        else:
            return None
        nc = 2 * s - coord
        rr, cc = (nc, c) if axis == 0 else (r, nc)
        if not (0 <= rr < H and 0 <= cc < W) or out[rr, cc]:
            return None
        out[rr, cc] = MARKER_COLOR
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not a two-spine bracket + outside-marker instance"
        if not np.array_equal(pred, o):
            return "output is not the spine reflection of markers"
    return None


def make_spine_reflect_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    sel_b = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_b[0, BRACKET_COLOR, 0, 0] = 1.0
    sel_m = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_m[0, MARKER_COLOR, 0, 0] = 1.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(sel_b, name="sel_b"),
        numpy_helper.from_array(sel_m, name="sel_m"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.ones((1, 1, 1, 3), dtype=np.float32), name="kern_h"),
        numpy_helper.from_array(np.ones((1, 1, 3, 1), dtype=np.float32), name="kern_v"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(2.0, dtype=np.float32), name="two"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]

    def reflect_nodes(prefix: str, flag: str, iota: str, five: str, row_side: bool) -> tuple[list, str]:
        """Reflect marker cells outside spines s1/s2 (taken from `flag` over `iota`)."""
        nodes = [
            onnx.helper.make_node("Mul", [flag, iota], [f"{prefix}_pos"]),
            onnx.helper.make_node("Sub", ["one", flag], [f"{prefix}_inv"]),
            onnx.helper.make_node("Mul", [f"{prefix}_inv", "big"], [f"{prefix}_inv_big"]),
            onnx.helper.make_node("Add", [f"{prefix}_pos", f"{prefix}_inv_big"], [f"{prefix}_masked"]),
            onnx.helper.make_node("ReduceMin", [f"{prefix}_masked"], [f"{prefix}_s1"], keepdims=1),
            onnx.helper.make_node("ReduceMax", [f"{prefix}_pos"], [f"{prefix}_s2"], keepdims=1),
            # Strictly-outside masks along this axis.
            onnx.helper.make_node("Sub", [f"{prefix}_s1", iota], [f"{prefix}_lt_raw"]),
            onnx.helper.make_node("Clip", [f"{prefix}_lt_raw"], [f"{prefix}_lt"], min=0.0, max=1.0),
            onnx.helper.make_node("Sub", [iota, f"{prefix}_s2"], [f"{prefix}_gt_raw"]),
            onnx.helper.make_node("Clip", [f"{prefix}_gt_raw"], [f"{prefix}_gt"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [five, f"{prefix}_lt"], [f"{prefix}_low"]),
            onnx.helper.make_node("Mul", [five, f"{prefix}_gt"], [f"{prefix}_high"]),
            # Reflection matrices about s1 and s2.
            onnx.helper.make_node("Add", [f"{prefix}_s1", f"{prefix}_s1"], [f"{prefix}_2s1"]),
            onnx.helper.make_node("Sub", ["s_sum", f"{prefix}_2s1"], [f"{prefix}_d1"]),
            onnx.helper.make_node("Mul", [f"{prefix}_d1", f"{prefix}_d1"], [f"{prefix}_d1sq"]),
            onnx.helper.make_node("Sub", ["one", f"{prefix}_d1sq"], [f"{prefix}_m1_raw"]),
            onnx.helper.make_node("Relu", [f"{prefix}_m1_raw"], [f"{prefix}_m1"]),
            onnx.helper.make_node("Add", [f"{prefix}_s2", f"{prefix}_s2"], [f"{prefix}_2s2"]),
            onnx.helper.make_node("Sub", ["s_sum", f"{prefix}_2s2"], [f"{prefix}_d2"]),
            onnx.helper.make_node("Mul", [f"{prefix}_d2", f"{prefix}_d2"], [f"{prefix}_d2sq"]),
            onnx.helper.make_node("Sub", ["one", f"{prefix}_d2sq"], [f"{prefix}_m2_raw"]),
            onnx.helper.make_node("Relu", [f"{prefix}_m2_raw"], [f"{prefix}_m2"]),
        ]
        if row_side:
            nodes += [
                onnx.helper.make_node("MatMul", [f"{prefix}_m1", f"{prefix}_low"], [f"{prefix}_r1"]),
                onnx.helper.make_node("MatMul", [f"{prefix}_m2", f"{prefix}_high"], [f"{prefix}_r2"]),
            ]
        else:
            nodes += [
                onnx.helper.make_node("MatMul", [f"{prefix}_low", f"{prefix}_m1"], [f"{prefix}_r1"]),
                onnx.helper.make_node("MatMul", [f"{prefix}_high", f"{prefix}_m2"], [f"{prefix}_r2"]),
            ]
        nodes.append(onnx.helper.make_node("Add", [f"{prefix}_r1", f"{prefix}_r2"], [f"{prefix}_out"]))
        return nodes, f"{prefix}_out"

    nodes = [
        onnx.helper.make_node("Mul", ["input", "sel_b"], ["b_chan"]),
        onnx.helper.make_node("ReduceSum", ["b_chan"], ["bracket"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "sel_m"], ["m_chan"]),
        onnx.helper.make_node("ReduceSum", ["m_chan"], ["five"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Spine lines: contiguous bracket runs of 3 horizontally / vertically.
        onnx.helper.make_node("Conv", ["bracket", "kern_h"], ["hcnt"], pads=[0, 1, 0, 1]),
        onnx.helper.make_node("Sub", ["hcnt", "two"], ["hcnt_m2"]),
        onnx.helper.make_node("Relu", ["hcnt_m2"], ["hrun"]),
        onnx.helper.make_node("ReduceSum", ["hrun"], ["hrow_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["hrow_raw"], ["hrow_flag"], min=0.0, max=1.0),
        onnx.helper.make_node("Conv", ["bracket", "kern_v"], ["vcnt"], pads=[1, 0, 1, 0]),
        onnx.helper.make_node("Sub", ["vcnt", "two"], ["vcnt_m2"]),
        onnx.helper.make_node("Relu", ["vcnt_m2"], ["vrun"]),
        onnx.helper.make_node("ReduceSum", ["vrun"], ["vcol_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["vcol_raw"], ["vcol_flag"], min=0.0, max=1.0),
        # Orientation flag.
        onnx.helper.make_node("ReduceSum", ["hrow_flag"], ["h_total"], keepdims=1),
        onnx.helper.make_node("Clip", ["h_total"], ["horiz"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "horiz"], ["vert"]),
        onnx.helper.make_node("Add", ["iota_r", "iota_c"], ["s_sum"]),
    ]
    row_nodes, row_out = reflect_nodes("rw", "hrow_flag", "iota_r", "five", row_side=True)
    col_nodes, col_out = reflect_nodes("cl", "vcol_flag", "iota_c", "five", row_side=False)
    nodes += row_nodes + col_nodes
    nodes += [
        onnx.helper.make_node("Mul", [row_out, "horiz"], ["row_sel"]),
        onnx.helper.make_node("Mul", [col_out, "vert"], ["col_sel"]),
        onnx.helper.make_node("Add", ["row_sel", "col_sel"], ["five_moved_raw"]),
        onnx.helper.make_node("Mul", ["five_moved_raw", "present"], ["five_moved"]),
        # Assemble output channels.
        onnx.helper.make_node("Mul", ["bracket", "sel_b"], ["fg_b"]),
        onnx.helper.make_node("Mul", ["five_moved", "sel_m"], ["fg_m"]),
        onnx.helper.make_node("Add", ["fg_b", "fg_m"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "spine_reflect", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> SpineReflectResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = SpineReflectResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_spine_reflect_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return SpineReflectResult(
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
    run_dir = args.work_dir / f"spine_reflect_{timestamp}"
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
