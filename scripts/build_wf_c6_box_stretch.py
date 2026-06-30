#!/usr/bin/env python3
"""Box-stretch-to-marker ONNX template (task 281 family).

Rule: the input has a 1-thick rectangular frame (a border colour ring around an
interior colour) plus an isolated marker of colour 8. The frame's edge facing
the marker stretches until it reaches the marker; equivalently the output is the
bounding box of ALL non-zero cells (frame + marker), drawn as a frame of the
border colour around an interior of the interior colour. The marker is consumed.

In-graph implementation (opset 10):
- nz = present - channel0 marks non-zero cells.
- box mask = bbox of nz: in_row (prefix-OR of row_has from both ends along H)
  AND in_col (prefix-OR of col_has from both ends along W), via log-doubling
  dilated shift convolutions.
- erosion (cell + all 4 neighbours set) of nz isolates the original interior:
  the interior colour is the one with eroded cells; the border colour is the
  other non-{0,8} colour. One-hot selectors built with int Equal on per-channel
  counts.
- ring = box & ~erode(box); interior = erode(box). Output =
  ring * border_oh + interior * inner_oh.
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
SHIFTS = [1, 2, 4, 8, 16]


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


def _erode(nz: np.ndarray) -> np.ndarray:
    s = nz.astype(int)
    c = s.copy()
    c[1:, :] += s[:-1, :]
    c[:-1, :] += s[1:, :]
    c[:, 1:] += s[:, :-1]
    c[:, :-1] += s[:, 1:]
    return c == 5


def _np_solve(inp: np.ndarray) -> np.ndarray | None:
    H, W = inp.shape
    nz = inp != 0
    if not nz.any():
        return None
    cols = set(np.unique(inp).tolist()) - {0, 8}
    if len(cols) != 2:
        return None
    er = _erode(nz)
    inner_counts = {c: int(((inp == c) & er).sum()) for c in cols}
    inner = [c for c in cols if inner_counts[c] > 0]
    if len(inner) != 1:
        return None
    inner = inner[0]
    border = [c for c in cols if c != inner][0]
    ys, xs = np.where(nz)
    r0, r1, c0, c1 = ys.min(), ys.max(), xs.min(), xs.max()
    out = np.zeros_like(inp)
    out[r0 : r1 + 1, c0 : c1 + 1] = inner
    out[r0, c0 : c1 + 1] = border
    out[r1, c0 : c1 + 1] = border
    out[r0 : r1 + 1, c0] = border
    out[r0 : r1 + 1, c1] = border
    return out


def detect(examples: list[dict]) -> tuple[bool, str]:
    for ex in examples:
        grid, expected = np.array(ex["input"]), np.array(ex["output"])
        if grid.shape != expected.shape:
            return False, "shape mismatch"
        pred = _np_solve(grid)
        if pred is None or not np.array_equal(pred, expected):
            return False, "numpy rule mismatch"
    return True, ""


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    zero_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    zero_sel[0, 0, 0, 0] = 1.0
    marker_mask = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    for c in range(CHANNELS):
        if c not in (0, 8):
            marker_mask[0, c, 0, 0] = 1.0
    one_const = np.ones((1, 1, 1, 1), dtype=np.float32)
    # directional taps
    up_tap = np.zeros((1, 1, 3, 1), dtype=np.float32)   # output[i]=input[i-d]
    up_tap[0, 0, 0, 0] = 1.0
    down_tap = np.zeros((1, 1, 3, 1), dtype=np.float32)  # output[i]=input[i+d]
    down_tap[0, 0, 2, 0] = 1.0
    left_tap = np.zeros((1, 1, 1, 3), dtype=np.float32)
    left_tap[0, 0, 0, 0] = 1.0
    right_tap = np.zeros((1, 1, 1, 3), dtype=np.float32)
    right_tap[0, 0, 0, 2] = 1.0
    cross5 = np.ones((1, 1, 3, 3), dtype=np.float32)
    cross5[0, 0, 0, 0] = cross5[0, 0, 0, 2] = cross5[0, 0, 2, 0] = cross5[0, 0, 2, 2] = 0.0

    inits = [
        numpy_helper.from_array(zero_sel, name="zero_sel"),
        numpy_helper.from_array(marker_mask, name="marker_mask"),
        numpy_helper.from_array(one_const, name="one_const"),
        numpy_helper.from_array(up_tap, name="up_tap"),
        numpy_helper.from_array(down_tap, name="down_tap"),
        numpy_helper.from_array(left_tap, name="left_tap"),
        numpy_helper.from_array(right_tap, name="right_tap"),
        numpy_helper.from_array(cross5, name="cross5"),
    ]

    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "zero_sel"], ["zero_oh"]),
        onnx.helper.make_node("ReduceSum", ["zero_oh"], ["zero"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "zero"], ["nz"]),
        # row_has / col_has
        onnx.helper.make_node("ReduceSum", ["nz"], ["row_sum"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_sum"], ["row_has"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["nz"], ["col_sum"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_sum"], ["col_has"], min=0.0, max=1.0),
    ]

    def prefix_or(src: str, tap: str, axis_pad, prefix: str) -> str:
        cur = src
        for k, d in enumerate(SHIFTS):
            # pads format for Conv is [H_begin, W_begin, H_end, W_end]; pad symmetrically
            # so the output keeps the spatial size, the tap selects the shifted cell.
            if axis_pad in ("up", "down"):
                pads = [d, 0, d, 0]
                ks = [3, 1]; dil = [d, 1]
            else:
                pads = [0, d, 0, d]
                ks = [1, 3]; dil = [1, d]
            nodes.append(
                onnx.helper.make_node("Conv", [cur, tap], [f"{prefix}_sh_{k}"],
                                      kernel_shape=ks, dilations=dil, pads=pads)
            )
            nodes.append(onnx.helper.make_node("Add", [cur, f"{prefix}_sh_{k}"], [f"{prefix}_raw_{k}"]))
            nodes.append(onnx.helper.make_node("Clip", [f"{prefix}_raw_{k}"], [f"{prefix}_{k}"], min=0.0, max=1.0))
            cur = f"{prefix}_{k}"
        return cur

    # in_row = (OR from above) AND (OR from below)
    or_down = prefix_or("row_has", "up_tap", "up", "rdown")    # accumulates from top -> any at/above
    or_up = prefix_or("row_has", "down_tap", "down", "rup")    # any at/below
    nodes.append(onnx.helper.make_node("Mul", [or_down, or_up], ["in_row"]))
    or_right = prefix_or("col_has", "left_tap", "left", "cright")
    or_left = prefix_or("col_has", "right_tap", "right", "cleft")
    nodes.append(onnx.helper.make_node("Mul", [or_right, or_left], ["in_col"]))
    nodes.append(onnx.helper.make_node("Mul", ["in_row", "in_col"], ["box"]))

    # interior = erode(box): conv with cross5 (5 taps) == 5
    five = np.asarray(5.0, dtype=np.float32)
    inits.append(numpy_helper.from_array(five, name="five"))
    nodes += [
        onnx.helper.make_node("Conv", ["box", "cross5"], ["box_cross"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        # interior = 1 where box_cross == 5 (box_cross in 0..5, so 5 - box_cross >= 0)
        onnx.helper.make_node("Sub", ["box_cross", "five"], ["bc_m5"]),
        onnx.helper.make_node("Clip", ["bc_m5"], ["bc_nonneg"], min=-1.0, max=0.0),
        onnx.helper.make_node("Add", ["bc_nonneg", "one_const"], ["interior"]),
        onnx.helper.make_node("Sub", ["box", "interior"], ["ring"]),
    ]

    # ----- colour detection -----
    # erode original nz: conv(nz, cross5) == 5 -> eroded cells
    nodes += [
        onnx.helper.make_node("Conv", ["nz", "cross5"], ["nz_cross"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Sub", ["nz_cross", "five"], ["nc_m5"]),
        onnx.helper.make_node("Clip", ["nc_m5"], ["nc_nonneg"], min=-1.0, max=0.0),
        onnx.helper.make_node("Add", ["nc_nonneg", "one_const"], ["eroded"]),  # 1 where nz_cross==5
        # per-channel eroded count
        onnx.helper.make_node("Mul", ["input", "eroded"], ["inner_cells"]),
        onnx.helper.make_node("ReduceSum", ["inner_cells"], ["inner_cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["inner_cnt"], ["inner_cnt_c"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["inner_cnt_c", "marker_mask"], ["inner_oh"]),
        # border = present marker channel that is not inner
        onnx.helper.make_node("ReduceSum", ["input"], ["chan_cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["chan_cnt"], ["chan_pos"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["chan_pos", "marker_mask"], ["present_marker"]),
        onnx.helper.make_node("Sub", ["present_marker", "inner_oh"], ["border_oh"]),
        # ----- compose output -----
        onnx.helper.make_node("Mul", ["interior", "inner_oh"], ["out_interior"]),
        onnx.helper.make_node("Mul", ["ring", "border_oh"], ["out_ring"]),
        # background = active grid cells not in the box -> colour 0
        onnx.helper.make_node("Sub", ["present", "box"], ["bg"]),
        onnx.helper.make_node("Mul", ["bg", "zero_sel"], ["out_bg"]),
        onnx.helper.make_node("Add", ["out_interior", "out_ring"], ["out_box"]),
        onnx.helper.make_node("Add", ["out_box", "out_bg"], ["output"]),
    ]

    graph = onnx.helper.make_graph(nodes, "box_stretch", [input_info], [output_info], inits)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
    if model_path.stat().st_size > int(1.44 * 1024 * 1024):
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
    ok, reason = detect(examples)
    if not ok:
        result.reason = reason
        return result
    model = make_model()
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(model, model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001
        result.status = "error"
        result.reason = str(exc)
        if model_path.exists():
            model_path.unlink()
        return result
    result.status = "solved"
    result.memory = memory
    result.params = params
    result.estimated_points = points
    result.model_path = str(model_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-ids", type=int, nargs="*", default=[281])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) if args.out else ROOT / "data" / "processed" / f"wf_c6_box_stretch_{stamp}"
    model_dir = out_dir / "models"
    raw_dir = ROOT / "data" / "raw" / "neurogolf-2026"

    results = []
    for tid in args.task_ids:
        tp = raw_dir / f"task{tid:03d}.json"
        if not tp.exists():
            continue
        r = build_task(tp, model_dir)
        results.append(asdict(r))
        print(r)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print("metrics:", out_dir / "metrics.json")


if __name__ == "__main__":
    main()
