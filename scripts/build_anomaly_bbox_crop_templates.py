#!/usr/bin/env python3
"""Anomaly bbox-crop ONNX templates (task310).

Rule family: a periodic texture contains one anomalous block; the output is
the input cropped to the bounding box of the color whose bbox area is
smallest (ties broken toward the lowest color via an area*16+channel key;
no ties occur in the data). Per-channel bboxes come from projections, the
winning channel from an exact min-key one-hot, and the crop translates the
FULL input with computed shift matrices. CROP task: every channel is masked
to zero outside the selected h x w extent.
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
BIG_POS = 100.0
BIG_AREA = 100000.0
KEY_SCALE = 16.0


@dataclass
class AnomalyBboxCropResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray | None:
    best = None
    areas = []
    for color in range(CHANNELS):
        mask = grid == color
        if not mask.any():
            continue
        rs, cs = np.where(mask)
        area = (rs.max() - rs.min() + 1) * (cs.max() - cs.min() + 1)
        areas.append(area)
        if best is None or area < best[0]:
            best = (area, rs.min(), rs.max(), cs.min(), cs.max())
    if best is None or sorted(areas)[:2].count(best[0]) > 1:
        return None  # min-area tie: the one-hot selection would break.
    _, r0, r1, c0, c1 = best
    box = grid[r0 : r1 + 1, c0 : c1 + 1]
    if box.shape != out_shape:
        return None
    return box


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = predict(i, o.shape)
        if pred is None:
            return "not an unambiguous min-bbox-area crop instance"
        if not np.array_equal(pred, o):
            return "output is not the min-bbox-area crop"
    return None


def make_anomaly_bbox_crop_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    iota_r = np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1)
    iota_c = np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH)
    chan_iota = np.arange(CHANNELS, dtype=np.float32).reshape(1, CHANNELS, 1, 1)
    initializers = [
        numpy_helper.from_array(iota_r, name="iota_r"),
        numpy_helper.from_array(iota_c, name="iota_c"),
        numpy_helper.from_array(iota_c - iota_r, name="ci_diff"),
        numpy_helper.from_array(iota_r - iota_c, name="ic_diff"),
        numpy_helper.from_array(chan_iota, name="chan_iota"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG_POS, dtype=np.float32), name="big_pos"),
        numpy_helper.from_array(np.asarray(BIG_AREA, dtype=np.float32), name="big_area"),
        numpy_helper.from_array(np.asarray(KEY_SCALE, dtype=np.float32), name="key_scale"),
    ]
    nodes = [
        # Per-channel bbox extents from row/col projections.
        onnx.helper.make_node("ReduceSum", ["input"], ["row_cnt"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_cnt"], ["row_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["input"], ["col_cnt"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_cnt"], ["col_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_prof", "iota_r"], ["row_pos"]),
        onnx.helper.make_node("ReduceMax", ["row_pos"], ["r_max"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "row_prof"], ["row_inv"]),
        onnx.helper.make_node("Mul", ["row_inv", "big_pos"], ["row_pen"]),
        onnx.helper.make_node("Add", ["row_pos", "row_pen"], ["row_masked"]),
        onnx.helper.make_node("ReduceMin", ["row_masked"], ["r_min"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Mul", ["col_prof", "iota_c"], ["col_pos"]),
        onnx.helper.make_node("ReduceMax", ["col_pos"], ["c_max"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "col_prof"], ["col_inv"]),
        onnx.helper.make_node("Mul", ["col_inv", "big_pos"], ["col_pen"]),
        onnx.helper.make_node("Add", ["col_pos", "col_pen"], ["col_masked"]),
        onnx.helper.make_node("ReduceMin", ["col_masked"], ["c_min"], axes=[2, 3], keepdims=1),
        # Areas with an absent-channel penalty and a lowest-color tiebreak key.
        onnx.helper.make_node("ReduceMax", ["row_prof"], ["has"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Sub", ["r_max", "r_min"], ["h_m1"]),
        onnx.helper.make_node("Add", ["h_m1", "one"], ["h_all"]),
        onnx.helper.make_node("Sub", ["c_max", "c_min"], ["w_m1"]),
        onnx.helper.make_node("Add", ["w_m1", "one"], ["w_all"]),
        onnx.helper.make_node("Mul", ["h_all", "w_all"], ["area"]),
        onnx.helper.make_node("Sub", ["one", "has"], ["absent"]),
        onnx.helper.make_node("Mul", ["absent", "big_area"], ["area_pen"]),
        onnx.helper.make_node("Add", ["area", "area_pen"], ["area_eff"]),
        onnx.helper.make_node("Mul", ["area_eff", "key_scale"], ["key_base"]),
        onnx.helper.make_node("Add", ["key_base", "chan_iota"], ["key"]),
        onnx.helper.make_node("ReduceMin", ["key"], ["key_min"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["key", "key_min"], ["key_d"]),
        onnx.helper.make_node("Mul", ["key_d", "key_d"], ["key_dsq"]),
        onnx.helper.make_node("Sub", ["one", "key_dsq"], ["sel_raw"]),
        onnx.helper.make_node("Relu", ["sel_raw"], ["sel"]),
        # Selected bbox origin and extent.
        onnx.helper.make_node("Mul", ["sel", "r_min"], ["r0_terms"]),
        onnx.helper.make_node("ReduceSum", ["r0_terms"], ["r0"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["sel", "c_min"], ["c0_terms"]),
        onnx.helper.make_node("ReduceSum", ["c0_terms"], ["c0"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["sel", "h_all"], ["h_terms"]),
        onnx.helper.make_node("ReduceSum", ["h_terms"], ["h_sel"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["sel", "w_all"], ["w_terms"]),
        onnx.helper.make_node("ReduceSum", ["w_terms"], ["w_sel"], axes=[1], keepdims=1),
        # Translate the full input so the bbox lands at the origin.
        onnx.helper.make_node("Sub", ["ci_diff", "r0"], ["tr_d"]),
        onnx.helper.make_node("Mul", ["tr_d", "tr_d"], ["tr_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tr_dsq"], ["tr_raw"]),
        onnx.helper.make_node("Relu", ["tr_raw"], ["t_rows"]),
        onnx.helper.make_node("Sub", ["ic_diff", "c0"], ["tc_d"]),
        onnx.helper.make_node("Mul", ["tc_d", "tc_d"], ["tc_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tc_dsq"], ["tc_raw"]),
        onnx.helper.make_node("Relu", ["tc_raw"], ["t_cols"]),
        onnx.helper.make_node("MatMul", ["t_rows", "input"], ["shifted_r"]),
        onnx.helper.make_node("MatMul", ["shifted_r", "t_cols"], ["moved"]),
        # Zero every channel outside the h x w output extent.
        onnx.helper.make_node("Sub", ["h_sel", "iota_r"], ["ex_r_raw"]),
        onnx.helper.make_node("Clip", ["ex_r_raw"], ["ex_r"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["w_sel", "iota_c"], ["ex_c_raw"]),
        onnx.helper.make_node("Clip", ["ex_c_raw"], ["ex_c"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["ex_r", "ex_c"], ["ex_mask"]),
        onnx.helper.make_node("Mul", ["moved", "ex_mask"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "anomaly_bbox_crop", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> AnomalyBboxCropResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = AnomalyBboxCropResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_anomaly_bbox_crop_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return AnomalyBboxCropResult(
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
    run_dir = args.work_dir / f"anomaly_bbox_crop_{timestamp}"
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
