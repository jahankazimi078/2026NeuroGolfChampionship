#!/usr/bin/env python3
"""Same-row/col marker pair connection with a distinct fill color (task350).

Rule: the grid contains isolated color-1 markers on a background of 0. Any two
markers sharing a row are joined by painting the cells strictly between them
with color 8; likewise for two markers sharing a column. Markers stay color 1.

Generalizing: a cell is between two markers in its row iff there is a marker to
its left AND a marker to its right (prefix/suffix OR via constant triangular
MatMuls); analogously for columns. The fill color (8) is painted on every such
between-cell that is not itself a marker. No positions are memorized.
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
MARKER = 1
FILL = 8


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
    h, w = grid.shape
    if set(np.unique(grid).tolist()) - {0, MARKER}:
        return None
    out = grid.copy()
    mask = grid == MARKER
    between = np.zeros((h, w), bool)
    for r in range(h):
        cols = np.where(mask[r])[0]
        if len(cols) >= 2:
            between[r, cols.min() + 1:cols.max()] = True
    for c in range(w):
        rows = np.where(mask[:, c])[0]
        if len(rows) >= 2:
            between[rows.min() + 1:rows.max(), c] = True
    between &= ~mask
    out[between] = FILL
    return out


def detect_rule(examples: list[dict]) -> str | None:
    saw = False
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        p = predict(i)
        if p is None:
            return "non {0,1} input"
        if not np.array_equal(p, o):
            return "not a marker-connect-8 instance"
        if (o == FILL).any():
            saw = True
    if not saw:
        return "no fill present"
    return None


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    marker_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    marker_sel[0, MARKER, 0, 0] = 1.0
    # strict prefix: tri_lt[k, j] = 1 iff k < j  (marker strictly left of j)
    tri_lt = np.triu(np.ones((WIDTH, WIDTH), dtype=np.float32), k=1)   # row k <= col? upper w/o diag
    tri_gt = np.tril(np.ones((WIDTH, WIDTH), dtype=np.float32), k=-1)  # k > j
    # build one-hot output via conv from [present, marker, between]
    out_w = np.zeros((CHANNELS, 3, 1, 1), dtype=np.float32)
    out_w[FILL, 2, 0, 0] = 1.0      # +between
    out_w[MARKER, 1, 0, 0] = 1.0    # +marker
    out_w[0, 0, 0, 0] = 1.0         # +present
    out_w[0, 1, 0, 0] = -1.0        # -marker
    out_w[0, 2, 0, 0] = -1.0        # -between
    initializers = [
        numpy_helper.from_array(marker_sel, name="W_marker"),
        numpy_helper.from_array(tri_lt, name="tri_lt"),
        numpy_helper.from_array(tri_gt, name="tri_gt"),
        numpy_helper.from_array(out_w, name="W_out"),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_marker"], ["marked"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Horizontal: marker strictly left / right of column j.
        onnx.helper.make_node("MatMul", ["marked", "tri_lt"], ["hleft_raw"]),
        onnx.helper.make_node("Clip", ["hleft_raw"], ["hleft"], min=0.0, max=1.0),
        onnx.helper.make_node("MatMul", ["marked", "tri_gt"], ["hright_raw"]),
        onnx.helper.make_node("Clip", ["hright_raw"], ["hright"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["hleft", "hright"], ["hfill"]),
        # Vertical: marker strictly above / below row i.
        onnx.helper.make_node("MatMul", ["tri_gt", "marked"], ["vtop_raw"]),
        onnx.helper.make_node("Clip", ["vtop_raw"], ["vtop"], min=0.0, max=1.0),
        onnx.helper.make_node("MatMul", ["tri_lt", "marked"], ["vbot_raw"]),
        onnx.helper.make_node("Clip", ["vbot_raw"], ["vbot"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["vtop", "vbot"], ["vfill"]),
        # between = (hfill OR vfill) AND NOT marker
        onnx.helper.make_node("Add", ["hfill", "vfill"], ["fill_raw"]),
        onnx.helper.make_node("Clip", ["fill_raw"], ["fill_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["fill_any", "marked"], ["between_raw"]),
        onnx.helper.make_node("Clip", ["between_raw"], ["between"], min=0.0, max=1.0),
        onnx.helper.make_node("Concat", ["present", "marked", "between"], ["feat"], axis=1),
        onnx.helper.make_node("Conv", ["feat", "W_out"], ["output"], kernel_shape=[1, 1]),
    ]
    graph = onnx.helper.make_graph(nodes, "marker_connect8", [input_info], [output_info], initializers)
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
    return Result(task_num, "solved", len(examples), memory, params, points, str(model_path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "wf_c7_marker_connect8")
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
