#!/usr/bin/env python3
"""Color-coded wall snapping (task340).

The grid has a 1-cell frame: top row, bottom row, left column, right column
each a single solid color (corners are background). Interior scattered dots
snap to the wall whose color matches them: a dot coloured like the top wall
moves straight up to the row just inside the top wall (same column); like the
bottom wall -> just inside the bottom; like the left/right wall -> just inside
that side (same row). Dots matching no wall colour vanish. The frame is kept.

Generalizing: wall colours, extents and destinations are all computed in-graph
from the present mask; nothing is memorised. Projections are disjoint (verified
on all examples) so they are simply summed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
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
class Result:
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
    if H < 3 or W < 3:
        return None
    top = grid[0, 1:W - 1]; bot = grid[H - 1, 1:W - 1]
    left = grid[1:H - 1, 0]; right = grid[1:H - 1, W - 1]
    tc, bc, lc, rc = top.max(), bot.max(), left.max(), right.max()
    out = np.zeros_like(grid)
    out[0, 1:W - 1] = top; out[H - 1, 1:W - 1] = bot
    out[1:H - 1, 0] = left; out[1:H - 1, W - 1] = right
    out[0, 0] = grid[0, 0]; out[0, W - 1] = grid[0, W - 1]
    out[H - 1, 0] = grid[H - 1, 0]; out[H - 1, W - 1] = grid[H - 1, W - 1]
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            v = grid[r, c]
            if v == 0:
                continue
            if v == tc:
                out[1, c] = v
            elif v == bc:
                out[H - 2, c] = v
            elif v == lc:
                out[r, 1] = v
            elif v == rc:
                out[r, W - 2] = v
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "shapes differ"
        p = predict(i)
        if p is None or not np.array_equal(p, o):
            return "not a wall-snap instance"
    return None


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    init = [
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(2.0, dtype=np.float32), name="two"),
    ]

    def relu_onehot(idx_name, target_name, out_name):
        # relu(1 - (idx - target)^2)
        return [
            onnx.helper.make_node("Sub", [idx_name, target_name], [out_name + "_d"]),
            onnx.helper.make_node("Mul", [out_name + "_d", out_name + "_d"], [out_name + "_d2"]),
            onnx.helper.make_node("Sub", ["one", out_name + "_d2"], [out_name + "_r"]),
            onnx.helper.make_node("Relu", [out_name + "_r"], [out_name]),
        ]

    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # extents
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("Sub", ["grid_h", "one"], ["hm1"]),
        onnx.helper.make_node("Sub", ["hm1", "one"], ["hm2"]),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        onnx.helper.make_node("Sub", ["grid_w", "one"], ["wm1"]),
        onnx.helper.make_node("Sub", ["wm1", "one"], ["wm2"]),
    ]
    # row/col selector one-hots (1,1,30,1) and (1,1,1,30)
    nodes += relu_onehot("iota_r", "one", "is_row1")           # row index == 1
    nodes += relu_onehot("iota_r", "hm2", "is_rowhm2")         # row == H-2
    nodes += relu_onehot("iota_c", "one", "is_col1")           # col == 1
    nodes += relu_onehot("iota_c", "wm2", "is_colwm2")         # col == W-2
    # frame selectors
    nodes += [
        onnx.helper.make_node("Mul", ["iota_r", "iota_r"], ["r2"]),
        onnx.helper.make_node("Sub", ["one", "r2"], ["isrow0_r"]),
        onnx.helper.make_node("Relu", ["isrow0_r"], ["is_row0"]),  # row==0
    ]
    nodes += relu_onehot("iota_r", "hm1", "is_rowlast")  # row==H-1
    nodes += [
        onnx.helper.make_node("Mul", ["iota_c", "iota_c"], ["c2"]),
        onnx.helper.make_node("Sub", ["one", "c2"], ["iscol0_r"]),
        onnx.helper.make_node("Relu", ["iscol0_r"], ["is_col0"]),  # col==0
    ]
    nodes += relu_onehot("iota_c", "wm1", "is_collast")  # col==W-1

    # Wall colour one-hots (1,10,1,1) = max over the wall line of input.
    nodes += [
        onnx.helper.make_node("Mul", ["input", "is_row0"], ["row0_cells"]),
        onnx.helper.make_node("ReduceMax", ["row0_cells"], ["T_raw"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Mul", ["T_raw", "chan_mask"], ["T"]),
        onnx.helper.make_node("Mul", ["input", "is_rowlast"], ["rowlast_cells"]),
        onnx.helper.make_node("ReduceMax", ["rowlast_cells"], ["B_raw"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Mul", ["B_raw", "chan_mask"], ["B"]),
        onnx.helper.make_node("Mul", ["input", "is_col0"], ["col0_cells"]),
        onnx.helper.make_node("ReduceMax", ["col0_cells"], ["L_raw"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Mul", ["L_raw", "chan_mask"], ["L"]),
        onnx.helper.make_node("Mul", ["input", "is_collast"], ["collast_cells"]),
        onnx.helper.make_node("ReduceMax", ["collast_cells"], ["R_raw"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Mul", ["R_raw", "chan_mask"], ["R"]),
    ]
    # frame mask (1,1,30,30): any of the four edges
    nodes += [
        onnx.helper.make_node("Add", ["is_row0", "is_rowlast"], ["fr_rows"]),
        onnx.helper.make_node("Add", ["is_col0", "is_collast"], ["fr_cols"]),
        onnx.helper.make_node("Add", ["fr_rows", "fr_cols"], ["frame_raw"]),
        onnx.helper.make_node("Clip", ["frame_raw"], ["frame"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "frame"], ["notframe"]),
        # interior present cells
        onnx.helper.make_node("Mul", ["present", "notframe"], ["interior"]),
        # frame one-hot kept
        onnx.helper.make_node("Mul", ["input", "frame"], ["frame_oh"]),
    ]
    # For each wall: match mask = sum_ch(input * Wall) within interior, then project.
    def project(wall, axis, place_sel, name):
        # match (1,1,30,30)
        out = [
            onnx.helper.make_node("Mul", ["input", wall], [name + "_m"]),
            onnx.helper.make_node("ReduceSum", [name + "_m"], [name + "_match_raw"], axes=[1], keepdims=1),
            onnx.helper.make_node("Mul", [name + "_match_raw", "interior"], [name + "_match"]),
            # reduce along axis, keepdims -> broadcastable line
            onnx.helper.make_node("ReduceMax", [name + "_match"], [name + "_line"], axes=[axis], keepdims=1),
            # place at destination row/col
            onnx.helper.make_node("Mul", [name + "_line", place_sel], [name + "_pos"]),
            # colour it with the wall one-hot
            onnx.helper.make_node("Mul", [name + "_pos", wall], [name + "_oh"]),
        ]
        return out

    nodes += project("T", 2, "is_row1", "top")     # collapse rows -> row 1
    nodes += project("B", 2, "is_rowhm2", "bot")   # collapse rows -> row H-2
    nodes += project("L", 3, "is_col1", "lft")     # collapse cols -> col 1
    nodes += project("R", 3, "is_colwm2", "rgt")   # collapse cols -> col W-2

    nodes += [
        onnx.helper.make_node("Add", ["top_oh", "bot_oh"], ["tb"]),
        onnx.helper.make_node("Add", ["lft_oh", "rgt_oh"], ["lr"]),
        onnx.helper.make_node("Add", ["tb", "lr"], ["proj"]),
        onnx.helper.make_node("Add", ["frame_oh", "proj"], ["placed"]),
        # occupied mask
        onnx.helper.make_node("ReduceSum", ["placed"], ["occ_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["occ_raw"], ["occ"], min=0.0, max=1.0),
        # background: present and not occupied -> channel 0
        onnx.helper.make_node("Sub", ["one", "occ"], ["notocc"]),
        onnx.helper.make_node("Mul", ["present", "notocc"], ["bg"]),
        # add bg into channel 0 via pad: build (1,10,30,30) with only ch0 = bg
        # use Concat of bg and 9 zero-like channels -> simpler: Conv from bg
        onnx.helper.make_node("Conv", ["bg", "W_ch0"], ["bg_oh"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Add", ["placed", "bg_oh"], ["output"]),
    ]
    ch0 = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    ch0[0, 0, 0, 0] = 1.0
    init.append(numpy_helper.from_array(ch0, name="W_ch0"))
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    init.append(numpy_helper.from_array(chan_mask, name="chan_mask"))

    graph = onnx.helper.make_graph(nodes, "wall_snap", [input_info], [output_info], init)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int):
    if model_path.stat().st_size > FILESIZE_LIMIT:
        raise RuntimeError("model file exceeds limit")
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
    return Result(task_num, "solved", len(examples), memory, params, points, str(model_path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "wf_c7_wall_snap")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()
    model_dir = args.out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{t:03d}.json" for t in args.task_ids}
        task_paths = [p for p in task_paths if p.name in wanted]
    results = []
    for idx, tp in enumerate(task_paths, 1):
        r = build_task(tp, model_dir)
        results.append(r)
        if r.status == "solved":
            print(f"[{idx}] task{r.task:03d} solved mem={r.memory} params={r.params} pts={r.estimated_points:.3f}", flush=True)
        else:
            print(f"[{idx}] task{r.task:03d} {r.status}: {r.reason}", flush=True)
    (args.out_dir / "metrics.json").write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    solved = [r for r in results if r.status == "solved"]
    print(json.dumps({"solved": len(solved), "points": sum(r.estimated_points or 0 for r in solved)}))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
