#!/usr/bin/env python3
"""Box-connector ONNX templates: aligned markers connect to a solid box.

Rule family (task064-style): on a dominant background color sit one solid
rectangle (box color) and a few single-cell markers (third color); colors
vary per example. Every marker that is row-aligned (or column-aligned) with
the box is joined to it by a marker-colored segment from the box edge up to
and including the marker; unaligned markers stay. The background channel is
the count-ArgMax channel, the box channel is the one whose cell count equals
its bounding-box area (and >= 2 cells), and fills use exact step masks.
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


@dataclass
class BoxConnectorResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    colors, counts = np.unique(grid, return_counts=True)
    bg = int(colors[np.argmax(counts)])
    rest = [int(c) for c in colors if c != bg]
    if len(rest) != 2:
        return None
    box_color, box = None, None
    for c in rest:
        cells = np.argwhere(grid == c)
        r0, r1 = cells[:, 0].min(), cells[:, 0].max()
        c0, c1 = cells[:, 1].min(), cells[:, 1].max()
        if len(cells) == (r1 - r0 + 1) * (c1 - c0 + 1) and len(cells) > 1:
            if box_color is not None:
                return None
            box_color, box = c, (r0, r1, c0, c1)
    if box_color is None:
        return None
    mk = [c for c in rest if c != box_color][0]
    r0, r1, c0, c1 = box
    pred = grid.copy()
    for r, c in np.argwhere(grid == mk):
        if r0 <= r <= r1 and not (c0 <= c <= c1):
            if c > c1:
                pred[r, c1 + 1 : c + 1] = mk
            else:
                pred[r, c:c0] = mk
        elif c0 <= c <= c1 and not (r0 <= r <= r1):
            if r > r1:
                pred[r1 + 1 : r + 1, c] = mk
            else:
                pred[r:r0, c] = mk
    return pred


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "no unique background/box/marker structure"
        if not np.array_equal(pred, o):
            return "output is not a box-connector fill"
    return None


def make_box_connector_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    iota_ch = np.arange(CHANNELS, dtype=np.int64).reshape(1, CHANNELS, 1, 1)
    initializers = [
        numpy_helper.from_array(iota_ch, name="iota_ch"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["input"], ["counts"], axes=[2, 3], keepdims=1),
        # Background = most frequent color.
        onnx.helper.make_node("ArgMax", ["counts"], ["bg_idx"], axis=1, keepdims=1),
        onnx.helper.make_node("Equal", ["bg_idx", "iota_ch"], ["bg_b"]),
        onnx.helper.make_node("Cast", ["bg_b"], ["bg_sel"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Sub", ["one", "bg_sel"], ["not_bg"]),
        # Per-channel bounding boxes.
        onnx.helper.make_node("ReduceSum", ["input"], ["rprof_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["rprof_raw"], ["rprof"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["input"], ["cprof_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["cprof_raw"], ["cprof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["rprof", "iota_r"], ["rw"]),
        onnx.helper.make_node("ReduceMax", ["rw"], ["r1"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "rprof"], ["rinv"]),
        onnx.helper.make_node("Mul", ["rinv", "big"], ["rbig"]),
        onnx.helper.make_node("Add", ["rw", "rbig"], ["rmasked"]),
        onnx.helper.make_node("ReduceMin", ["rmasked"], ["r0"], axes=[2], keepdims=1),
        onnx.helper.make_node("Mul", ["cprof", "iota_c"], ["cw"]),
        onnx.helper.make_node("ReduceMax", ["cw"], ["c1"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "cprof"], ["cinv"]),
        onnx.helper.make_node("Mul", ["cinv", "big"], ["cbig"]),
        onnx.helper.make_node("Add", ["cw", "cbig"], ["cmasked"]),
        onnx.helper.make_node("ReduceMin", ["cmasked"], ["c0"], axes=[3], keepdims=1),
        # Solid-rectangle flag per channel: count == area and count >= 2.
        onnx.helper.make_node("Sub", ["r1", "r0"], ["rspan_m1"]),
        onnx.helper.make_node("Add", ["rspan_m1", "one"], ["rspan"]),
        onnx.helper.make_node("Sub", ["c1", "c0"], ["cspan_m1"]),
        onnx.helper.make_node("Add", ["cspan_m1", "one"], ["cspan"]),
        onnx.helper.make_node("Mul", ["rspan", "cspan"], ["area"]),
        onnx.helper.make_node("Sub", ["counts", "area"], ["adiff"]),
        onnx.helper.make_node("Mul", ["adiff", "adiff"], ["adiff_sq"]),
        onnx.helper.make_node("Sub", ["one", "adiff_sq"], ["solid_raw"]),
        onnx.helper.make_node("Relu", ["solid_raw"], ["solid"]),
        onnx.helper.make_node("Sub", ["counts", "one"], ["cnt_m1"]),
        onnx.helper.make_node("Clip", ["cnt_m1"], ["multi"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["solid", "multi"], ["solid_multi"]),
        onnx.helper.make_node("Mul", ["solid_multi", "not_bg"], ["box_sel"]),
        # Marker channel: present, not bg, not box.
        onnx.helper.make_node("Clip", ["counts"], ["haschan"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["haschan", "bg_sel"], ["nb"]),
        onnx.helper.make_node("Sub", ["nb", "box_sel"], ["mk_sel_raw"]),
        onnx.helper.make_node("Relu", ["mk_sel_raw"], ["mk_sel"]),
        # Scalar box extremes (selected channel).
        onnx.helper.make_node("Mul", ["r0", "box_sel"], ["br0_w"]),
        onnx.helper.make_node("ReduceSum", ["br0_w"], ["br0"], keepdims=1),
        onnx.helper.make_node("Mul", ["r1", "box_sel"], ["br1_w"]),
        onnx.helper.make_node("ReduceSum", ["br1_w"], ["br1"], keepdims=1),
        onnx.helper.make_node("Mul", ["c0", "box_sel"], ["bc0_w"]),
        onnx.helper.make_node("ReduceSum", ["bc0_w"], ["bc0"], keepdims=1),
        onnx.helper.make_node("Mul", ["c1", "box_sel"], ["bc1_w"]),
        onnx.helper.make_node("ReduceSum", ["bc1_w"], ["bc1"], keepdims=1),
        # Marker mask and alignment bands.
        onnx.helper.make_node("Mul", ["input", "mk_sel"], ["mk_chan"]),
        onnx.helper.make_node("ReduceSum", ["mk_chan"], ["m"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["iota_r", "br0"], ["row_ge_raw"]),
        onnx.helper.make_node("Add", ["row_ge_raw", "one"], ["row_ge_m"]),
        onnx.helper.make_node("Clip", ["row_ge_m"], ["row_ge"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["br1", "iota_r"], ["row_le_raw"]),
        onnx.helper.make_node("Add", ["row_le_raw", "one"], ["row_le_m"]),
        onnx.helper.make_node("Clip", ["row_le_m"], ["row_le"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_ge", "row_le"], ["row_in"]),
        onnx.helper.make_node("Sub", ["iota_c", "bc0"], ["col_ge_raw"]),
        onnx.helper.make_node("Add", ["col_ge_raw", "one"], ["col_ge_m"]),
        onnx.helper.make_node("Clip", ["col_ge_m"], ["col_ge"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["bc1", "iota_c"], ["col_le_raw"]),
        onnx.helper.make_node("Add", ["col_le_raw", "one"], ["col_le_m"]),
        onnx.helper.make_node("Clip", ["col_le_m"], ["col_le"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["col_ge", "col_le"], ["col_in"]),
        onnx.helper.make_node("Sub", ["one", "col_in"], ["col_out"]),
        onnx.helper.make_node("Sub", ["one", "row_in"], ["row_out"]),
    ]
    fill_terms = []
    # Horizontal fills (markers in box rows, outside box cols).
    for side, side_mask, edge, sign in (("R", "col_gt", "bc1", +1), ("L", "col_lt", "bc0", -1)):
        if sign > 0:
            nodes += [
                onnx.helper.make_node("Sub", ["iota_c", "bc1"], [f"{side}_off"]),
            ]
        else:
            nodes += [
                onnx.helper.make_node("Sub", ["bc0", "iota_c"], [f"{side}_off"]),
            ]
        nodes += [
            onnx.helper.make_node("Clip", [f"{side}_off"], [f"{side}_side"], min=0.0, max=1.0),
            # Markers on this side within box rows.
            onnx.helper.make_node("Mul", ["m", "row_in"], [f"{side}_m_rows"]),
            onnx.helper.make_node("Mul", [f"{side}_m_rows", f"{side}_side"], [f"{side}_md"]),
            onnx.helper.make_node("ReduceSum", [f"{side}_md"], [f"{side}_exists_raw"], axes=[3], keepdims=1),
            onnx.helper.make_node("Clip", [f"{side}_exists_raw"], [f"{side}_exists"], min=0.0, max=1.0),
            # Marker distance from the box edge per row.
            onnx.helper.make_node("Mul", [f"{side}_md", f"{side}_off"], [f"{side}_dist_w"]),
            onnx.helper.make_node("ReduceMax", [f"{side}_dist_w"], [f"{side}_dist"], axes=[3], keepdims=1),
            # Fill: 1 <= off <= dist on marker rows.
            onnx.helper.make_node("Sub", [f"{side}_dist", f"{side}_off"], [f"{side}_inrange_raw"]),
            onnx.helper.make_node("Add", [f"{side}_inrange_raw", "one"], [f"{side}_inrange_m"]),
            onnx.helper.make_node("Clip", [f"{side}_inrange_m"], [f"{side}_inrange"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"{side}_inrange", f"{side}_side"], [f"{side}_span"]),
            onnx.helper.make_node("Mul", [f"{side}_span", f"{side}_exists"], [f"{side}_fill_rows"]),
            onnx.helper.make_node("Mul", [f"{side}_fill_rows", "row_in"], [f"{side}_fill"]),
        ]
        fill_terms.append(f"{side}_fill")
    # Vertical fills (markers in box cols, outside box rows).
    for side, edge, sign in (("D", "br1", +1), ("U", "br0", -1)):
        if sign > 0:
            nodes += [onnx.helper.make_node("Sub", ["iota_r", "br1"], [f"{side}_off"])]
        else:
            nodes += [onnx.helper.make_node("Sub", ["br0", "iota_r"], [f"{side}_off"])]
        nodes += [
            onnx.helper.make_node("Clip", [f"{side}_off"], [f"{side}_side"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", ["m", "col_in"], [f"{side}_m_cols"]),
            onnx.helper.make_node("Mul", [f"{side}_m_cols", f"{side}_side"], [f"{side}_md"]),
            onnx.helper.make_node("ReduceSum", [f"{side}_md"], [f"{side}_exists_raw"], axes=[2], keepdims=1),
            onnx.helper.make_node("Clip", [f"{side}_exists_raw"], [f"{side}_exists"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"{side}_md", f"{side}_off"], [f"{side}_dist_w"]),
            onnx.helper.make_node("ReduceMax", [f"{side}_dist_w"], [f"{side}_dist"], axes=[2], keepdims=1),
            onnx.helper.make_node("Sub", [f"{side}_dist", f"{side}_off"], [f"{side}_inrange_raw"]),
            onnx.helper.make_node("Add", [f"{side}_inrange_raw", "one"], [f"{side}_inrange_m"]),
            onnx.helper.make_node("Clip", [f"{side}_inrange_m"], [f"{side}_inrange"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"{side}_inrange", f"{side}_side"], [f"{side}_span"]),
            onnx.helper.make_node("Mul", [f"{side}_span", f"{side}_exists"], [f"{side}_fill_cols"]),
            onnx.helper.make_node("Mul", [f"{side}_fill_cols", "col_in"], [f"{side}_fill"]),
        ]
        fill_terms.append(f"{side}_fill")
    nodes += [
        onnx.helper.make_node("Add", [fill_terms[0], fill_terms[1]], ["fill_h"]),
        onnx.helper.make_node("Add", [fill_terms[2], fill_terms[3]], ["fill_v"]),
        onnx.helper.make_node("Add", ["fill_h", "fill_v"], ["fill_all_raw"]),
        onnx.helper.make_node("Clip", ["fill_all_raw"], ["fill_clip"], min=0.0, max=1.0),
        # Only repaint background cells (keep box and original markers intact).
        onnx.helper.make_node("Mul", ["input", "bg_sel"], ["bg_chan"]),
        onnx.helper.make_node("ReduceSum", ["bg_chan"], ["bg_cells"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["fill_clip", "bg_cells"], ["fill"]),
        onnx.helper.make_node("Mul", ["fill", "mk_sel"], ["fill_mk"]),
        onnx.helper.make_node("Mul", ["fill", "bg_sel"], ["fill_bg"]),
        onnx.helper.make_node("Add", ["input", "fill_mk"], ["with_fill"]),
        onnx.helper.make_node("Sub", ["with_fill", "fill_bg"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "box_connector", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> BoxConnectorResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = BoxConnectorResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_box_connector_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return BoxConnectorResult(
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
    run_dir = args.work_dir / f"box_connector_{timestamp}"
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
