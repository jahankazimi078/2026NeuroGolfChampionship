#!/usr/bin/env python3
"""Block-teleport ONNX templates: a marked 3x3 block jumps to a named slot.

Rule family (task163): an 11x11 grid is split by full color-5 separator
lines at rows/cols 3 and 7 into a 3x3 arrangement of 3x3 blocks. Exactly one
cell has color 4; its block is the payload, and its local position within
that block (row mod 4, col mod 4) names the destination block. The output is
the separator grid plus the payload block's content moved to the destination
block; all other blocks clear. The shift (a dynamic multiple of 4) is applied
with one-hot translation matrices relu(1 - (i - j - shift)^2), and the local
offsets come from integer Mod by 4 inside the graph.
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
GRID = 11
SEP_COLOR = 5
MARK_COLOR = 4
SEP_LINES = (3, 7)


@dataclass
class BlockTeleportResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    if grid.shape != (GRID, GRID):
        return None
    for s in SEP_LINES:
        if not (np.all(grid[s] == SEP_COLOR) and np.all(grid[:, s] == SEP_COLOR)):
            return None
    marks = np.argwhere(grid == MARK_COLOR)
    if len(marks) != 1:
        return None
    r4, c4 = marks[0]
    br, bc = r4 // 4, c4 // 4
    lr, lc = r4 % 4, c4 % 4
    pred = np.zeros_like(grid)
    for s in SEP_LINES:
        pred[s] = SEP_COLOR
        pred[:, s] = SEP_COLOR
    pred[4 * lr : 4 * lr + 3, 4 * lc : 4 * lc + 3] = grid[4 * br : 4 * br + 3, 4 * bc : 4 * bc + 3]
    return pred


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not an 11x11 separator grid with a single color-4 mark"
        if not np.array_equal(pred, o):
            return "output is not the marked block teleported to its named slot"
    return None


def make_block_teleport_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    sel_mark = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_mark[0, MARK_COLOR, 0, 0] = 1.0
    sel_sep = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_sep[0, SEP_COLOR, 0, 0] = 1.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    seprows = np.zeros((1, 1, HEIGHT, 1), dtype=np.float32)
    sepcols = np.zeros((1, 1, 1, WIDTH), dtype=np.float32)
    for s in SEP_LINES:
        seprows[0, 0, s, 0] = 1.0
        sepcols[0, 0, 0, s] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(sel_mark, name="sel_mark"),
        numpy_helper.from_array(sel_sep, name="sel_sep"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(seprows, name="seprows"),
        numpy_helper.from_array(sepcols, name="sepcols"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four_f"),
        numpy_helper.from_array(np.asarray([4], dtype=np.int64), name="four_i"),
    ]

    def axis_nodes(prefix: str, coord: str, iota: str) -> list:
        """Block mask + shift target for one axis given the mark coordinate."""
        return [
            # local offset l = coord mod 4; source block top = coord - l; shift = 4*l - top.
            onnx.helper.make_node("Cast", [coord], [f"{prefix}_ci"], to=onnx.TensorProto.INT64),
            onnx.helper.make_node("Mod", [f"{prefix}_ci", "four_i"], [f"{prefix}_li"]),
            onnx.helper.make_node("Cast", [f"{prefix}_li"], [f"{prefix}_l"], to=onnx.TensorProto.FLOAT),
            onnx.helper.make_node("Sub", [coord, f"{prefix}_l"], [f"{prefix}_src"]),
            onnx.helper.make_node("Mul", [f"{prefix}_l", "four_f"], [f"{prefix}_dst"]),
            onnx.helper.make_node("Sub", [f"{prefix}_dst", f"{prefix}_src"], [f"{prefix}_shift"]),
            # Source block mask along this axis: src <= i <= src + 2.
            onnx.helper.make_node("Sub", [iota, f"{prefix}_src"], [f"{prefix}_t"]),
            onnx.helper.make_node("Add", [f"{prefix}_t", "one"], [f"{prefix}_ge_raw"]),
            onnx.helper.make_node("Clip", [f"{prefix}_ge_raw"], [f"{prefix}_ge"], min=0.0, max=1.0),
            onnx.helper.make_node("Sub", ["three", f"{prefix}_t"], [f"{prefix}_le_raw"]),
            onnx.helper.make_node("Clip", [f"{prefix}_le_raw"], [f"{prefix}_le"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"{prefix}_ge", f"{prefix}_le"], [f"{prefix}_mask"]),
        ]

    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "sel_mark"], ["mark_chan"]),
        onnx.helper.make_node("ReduceSum", ["mark_chan"], ["mark_map"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["mark_map", "iota_r"], ["mark_r"]),
        onnx.helper.make_node("ReduceSum", ["mark_r"], ["r4"], keepdims=1),
        onnx.helper.make_node("Mul", ["mark_map", "iota_c"], ["mark_c"]),
        onnx.helper.make_node("ReduceSum", ["mark_c"], ["c4"], keepdims=1),
    ]
    nodes += axis_nodes("rw", "r4", "iota_r")
    nodes += axis_nodes("cl", "c4", "iota_c")
    nodes += [
        # Payload content (foreground channels only, inside the source block).
        onnx.helper.make_node("Mul", ["marked", "rw_mask"], ["content_r"]),
        onnx.helper.make_node("Mul", ["content_r", "cl_mask"], ["content"]),
        # Translation matrices: T_r[i,j] = 1 iff i - j = shift (rows), same for cols.
        onnx.helper.make_node("Sub", ["iota_r", "iota_c"], ["rc_diff"]),
        onnx.helper.make_node("Sub", ["rc_diff", "rw_shift"], ["tr_d"]),
        onnx.helper.make_node("Mul", ["tr_d", "tr_d"], ["tr_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tr_dsq"], ["tr_raw"]),
        onnx.helper.make_node("Relu", ["tr_raw"], ["t_rows"]),
        onnx.helper.make_node("Sub", ["iota_c", "iota_r"], ["cr_diff"]),
        onnx.helper.make_node("Sub", ["cr_diff", "cl_shift"], ["tc_d"]),
        onnx.helper.make_node("Mul", ["tc_d", "tc_d"], ["tc_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tc_dsq"], ["tc_raw"]),
        onnx.helper.make_node("Relu", ["tc_raw"], ["t_cols"]),
        onnx.helper.make_node("MatMul", ["t_rows", "content"], ["shift_r"]),
        onnx.helper.make_node("MatMul", ["shift_r", "t_cols"], ["moved"]),
        # Separator lattice (constant 11x11 layout) clipped to the active grid.
        onnx.helper.make_node("Add", ["seprows", "sepcols"], ["sep_sum"]),
        onnx.helper.make_node("Clip", ["sep_sum"], ["sep_flat"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["sep_flat", "present"], ["sep_grid"]),
        onnx.helper.make_node("Mul", ["sep_grid", "sel_sep"], ["sep_fg"]),
        onnx.helper.make_node("Add", ["moved", "sep_fg"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "block_teleport", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> BlockTeleportResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = BlockTeleportResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_block_teleport_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return BlockTeleportResult(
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
    run_dir = args.work_dir / f"block_teleport_{timestamp}"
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
