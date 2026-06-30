#!/usr/bin/env python3
"""Frame-interior-crop ONNX templates: crop the noise inside a hollow rectangle.

Rule family (task029): a dense noisy grid contains exactly one hollow rectangle
outline drawn in a color that appears nowhere else; the output is the grid
content strictly inside the frame (frame excluded). The frame channel is the
unique color whose cells form exactly the perimeter of their own bounding box
(edges >= 3): per channel the score
  (cnt_top-w)^2 + (cnt_bot-w)^2 + (cnt_left-h)^2 + (cnt_right-h)^2
  + (count - (2(h+w)-4))^2 + relu(3-h) + relu(3-w) + BIG*absent
is zero iff the channel is the frame, turned into an exact one-hot with
relu(1 - score). The interior is translated to the origin with the dynamic
permutation MatMuls relu(1 - (j - i - (r0+1))^2) and masked to the interior
extent (h-2) x (w-2) so every channel is zero outside the cropped output.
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
BIG_COUNT = 2000.0
BIG_POS = 100.0


@dataclass
class FrameInteriorCropResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray | None:
    winners = []
    for c in range(1, 10):
        cells = grid == c
        if not cells.any():
            continue
        rs, cs = np.where(cells)
        r0, r1, c0, c1 = rs.min(), rs.max(), cs.min(), cs.max()
        h, w = r1 - r0 + 1, c1 - c0 + 1
        peri = 2 * (h + w) - 4
        score = (
            (cells[r0].sum() - w) ** 2
            + (cells[r1].sum() - w) ** 2
            + (cells[:, c0].sum() - h) ** 2
            + (cells[:, c1].sum() - h) ** 2
            + (cells.sum() - peri) ** 2
            + max(0, 3 - h)
            + max(0, 3 - w)
        )
        if score == 0:
            winners.append((r0, r1, c0, c1))
    if len(winners) != 1:
        return None
    r0, r1, c0, c1 = winners[0]
    interior = grid[r0 + 1 : r1, c0 + 1 : c1]
    if interior.shape != out_shape:
        return None
    return interior


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = predict(i, o.shape)
        if pred is None:
            return "no unique exact-outline frame matching the output shape"
        if not np.array_equal(pred, o):
            return "output is not the frame interior"
    return None


def make_frame_interior_crop_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(2.0, dtype=np.float32), name="two"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
        numpy_helper.from_array(np.asarray(BIG_COUNT, dtype=np.float32), name="big_cnt"),
        numpy_helper.from_array(np.asarray(BIG_POS, dtype=np.float32), name="big_pos"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        # Per-channel row/column occupancy and total cell counts.
        onnx.helper.make_node("ReduceSum", ["marked"], ["rowcnt"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["marked"], ["colcnt"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["rowcnt"], ["row_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("Clip", ["colcnt"], ["col_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["rowcnt"], ["cnt"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["cnt"], ["has"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "has"], ["has_inv"]),
        # Per-channel bounding boxes (absent channels get BIG-penalized mins).
        onnx.helper.make_node("Mul", ["row_prof", "iota_r"], ["row_pos"]),
        onnx.helper.make_node("Sub", ["one", "row_prof"], ["row_inv"]),
        onnx.helper.make_node("Mul", ["row_inv", "big_pos"], ["row_pen"]),
        onnx.helper.make_node("Add", ["row_pos", "row_pen"], ["row_masked"]),
        onnx.helper.make_node("ReduceMin", ["row_masked"], ["rmin"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["row_pos"], ["rmax"], axes=[2], keepdims=1),
        onnx.helper.make_node("Mul", ["col_prof", "iota_c"], ["col_pos"]),
        onnx.helper.make_node("Sub", ["one", "col_prof"], ["col_inv"]),
        onnx.helper.make_node("Mul", ["col_inv", "big_pos"], ["col_pen"]),
        onnx.helper.make_node("Add", ["col_pos", "col_pen"], ["col_masked"]),
        onnx.helper.make_node("ReduceMin", ["col_masked"], ["cmin"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["col_pos"], ["cmax"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["rmax", "rmin"], ["h_m1"]),
        onnx.helper.make_node("Add", ["h_m1", "one"], ["box_h"]),
        onnx.helper.make_node("Sub", ["cmax", "cmin"], ["w_m1"]),
        onnx.helper.make_node("Add", ["w_m1", "one"], ["box_w"]),
        # Cell counts on each bbox edge via exact row/col one-hots.
        onnx.helper.make_node("Sub", ["iota_r", "rmin"], ["top_d"]),
        onnx.helper.make_node("Mul", ["top_d", "top_d"], ["top_dsq"]),
        onnx.helper.make_node("Sub", ["one", "top_dsq"], ["top_raw"]),
        onnx.helper.make_node("Relu", ["top_raw"], ["top_oh"]),
        onnx.helper.make_node("Mul", ["rowcnt", "top_oh"], ["top_sel"]),
        onnx.helper.make_node("ReduceSum", ["top_sel"], ["cnt_top"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["iota_r", "rmax"], ["bot_d"]),
        onnx.helper.make_node("Mul", ["bot_d", "bot_d"], ["bot_dsq"]),
        onnx.helper.make_node("Sub", ["one", "bot_dsq"], ["bot_raw"]),
        onnx.helper.make_node("Relu", ["bot_raw"], ["bot_oh"]),
        onnx.helper.make_node("Mul", ["rowcnt", "bot_oh"], ["bot_sel"]),
        onnx.helper.make_node("ReduceSum", ["bot_sel"], ["cnt_bot"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["iota_c", "cmin"], ["lft_d"]),
        onnx.helper.make_node("Mul", ["lft_d", "lft_d"], ["lft_dsq"]),
        onnx.helper.make_node("Sub", ["one", "lft_dsq"], ["lft_raw"]),
        onnx.helper.make_node("Relu", ["lft_raw"], ["lft_oh"]),
        onnx.helper.make_node("Mul", ["colcnt", "lft_oh"], ["lft_sel"]),
        onnx.helper.make_node("ReduceSum", ["lft_sel"], ["cnt_lft"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["iota_c", "cmax"], ["rgt_d"]),
        onnx.helper.make_node("Mul", ["rgt_d", "rgt_d"], ["rgt_dsq"]),
        onnx.helper.make_node("Sub", ["one", "rgt_dsq"], ["rgt_raw"]),
        onnx.helper.make_node("Relu", ["rgt_raw"], ["rgt_oh"]),
        onnx.helper.make_node("Mul", ["colcnt", "rgt_oh"], ["rgt_sel"]),
        onnx.helper.make_node("ReduceSum", ["rgt_sel"], ["cnt_rgt"], axes=[3], keepdims=1),
        # Outline score: zero iff the channel is exactly its bbox perimeter.
        onnx.helper.make_node("Add", ["box_h", "box_w"], ["hw"]),
        onnx.helper.make_node("Mul", ["hw", "two"], ["hw2"]),
        onnx.helper.make_node("Sub", ["hw2", "four"], ["peri"]),
        onnx.helper.make_node("Sub", ["cnt_top", "box_w"], ["d1"]),
        onnx.helper.make_node("Mul", ["d1", "d1"], ["d1s"]),
        onnx.helper.make_node("Sub", ["cnt_bot", "box_w"], ["d2"]),
        onnx.helper.make_node("Mul", ["d2", "d2"], ["d2s"]),
        onnx.helper.make_node("Sub", ["cnt_lft", "box_h"], ["d3"]),
        onnx.helper.make_node("Mul", ["d3", "d3"], ["d3s"]),
        onnx.helper.make_node("Sub", ["cnt_rgt", "box_h"], ["d4"]),
        onnx.helper.make_node("Mul", ["d4", "d4"], ["d4s"]),
        onnx.helper.make_node("Sub", ["cnt", "peri"], ["d5"]),
        onnx.helper.make_node("Mul", ["d5", "d5"], ["d5s"]),
        onnx.helper.make_node("Sub", ["three", "box_h"], ["h_small_raw"]),
        onnx.helper.make_node("Relu", ["h_small_raw"], ["h_small"]),
        onnx.helper.make_node("Sub", ["three", "box_w"], ["w_small_raw"]),
        onnx.helper.make_node("Relu", ["w_small_raw"], ["w_small"]),
        onnx.helper.make_node("Mul", ["has_inv", "big_cnt"], ["empty_pen"]),
        onnx.helper.make_node("Add", ["d1s", "d2s"], ["s12"]),
        onnx.helper.make_node("Add", ["d3s", "d4s"], ["s34"]),
        onnx.helper.make_node("Add", ["s12", "s34"], ["s14"]),
        onnx.helper.make_node("Add", ["s14", "d5s"], ["s15"]),
        onnx.helper.make_node("Add", ["h_small", "w_small"], ["s_small"]),
        onnx.helper.make_node("Add", ["s15", "s_small"], ["s16"]),
        onnx.helper.make_node("Add", ["s16", "empty_pen"], ["score"]),
        onnx.helper.make_node("Sub", ["one", "score"], ["oh_raw"]),
        onnx.helper.make_node("Relu", ["oh_raw"], ["frame_oh"]),
        # Frame bbox -> interior origin shift and interior extent.
        onnx.helper.make_node("Mul", ["frame_oh", "rmin"], ["r0_g"]),
        onnx.helper.make_node("ReduceSum", ["r0_g"], ["r0"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["frame_oh", "cmin"], ["c0_g"]),
        onnx.helper.make_node("ReduceSum", ["c0_g"], ["c0"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["frame_oh", "box_h"], ["hf_g"]),
        onnx.helper.make_node("ReduceSum", ["hf_g"], ["h_f"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["frame_oh", "box_w"], ["wf_g"]),
        onnx.helper.make_node("ReduceSum", ["wf_g"], ["w_f"], axes=[1], keepdims=1),
        onnx.helper.make_node("Add", ["r0", "one"], ["shift_r"]),
        onnx.helper.make_node("Add", ["c0", "one"], ["shift_c"]),
        onnx.helper.make_node("Sub", ["h_f", "two"], ["h_int"]),
        onnx.helper.make_node("Sub", ["w_f", "two"], ["w_int"]),
        # Translate the interior to the origin: T_r[i,j] = 1 iff j = i + shift_r.
        onnx.helper.make_node("Sub", ["iota_c", "iota_r"], ["ci_diff"]),
        onnx.helper.make_node("Sub", ["ci_diff", "shift_r"], ["tr_d"]),
        onnx.helper.make_node("Mul", ["tr_d", "tr_d"], ["tr_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tr_dsq"], ["tr_raw"]),
        onnx.helper.make_node("Relu", ["tr_raw"], ["t_rows"]),
        onnx.helper.make_node("Sub", ["iota_r", "iota_c"], ["ic_diff"]),
        onnx.helper.make_node("Sub", ["ic_diff", "shift_c"], ["tc_d"]),
        onnx.helper.make_node("Mul", ["tc_d", "tc_d"], ["tc_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tc_dsq"], ["tc_raw"]),
        onnx.helper.make_node("Relu", ["tc_raw"], ["t_cols"]),
        onnx.helper.make_node("MatMul", ["t_rows", "input"], ["shift_rows"]),
        onnx.helper.make_node("MatMul", ["shift_rows", "t_cols"], ["moved"]),
        # All channels zero outside the interior extent (h-2) x (w-2).
        onnx.helper.make_node("Sub", ["h_int", "iota_r"], ["row_ok_raw"]),
        onnx.helper.make_node("Clip", ["row_ok_raw"], ["row_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["w_int", "iota_c"], ["col_ok_raw"]),
        onnx.helper.make_node("Clip", ["col_ok_raw"], ["col_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_ok", "col_ok"], ["out_mask"]),
        onnx.helper.make_node("Mul", ["moved", "out_mask"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "frame_interior_crop", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> FrameInteriorCropResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = FrameInteriorCropResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_frame_interior_crop_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return FrameInteriorCropResult(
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
    run_dir = args.work_dir / f"frame_interior_crop_{timestamp}"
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
