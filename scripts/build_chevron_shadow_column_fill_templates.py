#!/usr/bin/env python3
"""Chevron-shadow column fill ONNX templates.

Rule family (task165): the grid has one connected chevron/mountain blob of
color D and scattered dots of color C. For every column that contains a C-dot
strictly below the lowest D-cell of that column, the column is filled with C
from the row just below the lowest D-cell down to the grid bottom.

D is identified as the color having at least one cell with >= 4 same-color
8-neighbors (verified: the dot color never has such a cell, the chevron always
has >= 3 of them). The below-lowest-D shadow is computed with an
upper-triangular ones MatMul, and the fill is the product of the shadow and a
per-column trigger flag.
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


@dataclass
class ChevronShadowResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(g: np.ndarray) -> np.ndarray | str:
    H, W = g.shape
    chevrons, dots = [], []
    for c in range(1, 10):
        m = (g == c).astype(int)
        if m.sum() == 0:
            continue
        p = np.pad(m, 1)
        nb = sum(
            np.roll(np.roll(p, di, 0), dj, 1)
            for di in (-1, 0, 1)
            for dj in (-1, 0, 1)
            if (di, dj) != (0, 0)
        )[1:-1, 1:-1]
        if ((m == 1) & (nb >= 4)).any():
            chevrons.append(c)
        else:
            dots.append(c)
    if len(chevrons) != 1 or len(dots) != 1:
        return f"D/C split failed: D={chevrons} C={dots}"
    D, C = chevrons[0], dots[0]
    dm, cm = g == D, g == C
    out = g.copy()
    for j in range(W):
        drows = np.where(dm[:, j])[0]
        if len(drows) == 0:
            continue
        lo = drows.max()
        if cm[lo + 1 :, j].any():
            for i in range(lo + 1, H):
                if out[i, j] == 0:
                    out[i, j] = C
                elif out[i, j] != C:
                    return f"fill conflict at ({i},{j})"
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if isinstance(pred, str):
            return pred
        if not np.array_equal(pred, o):
            return "output is not a chevron-shadow column fill"
    return None


def make_chevron_shadow_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    ring = np.ones((CHANNELS, 1, 3, 3), dtype=np.float32)
    ring[:, :, 1, 1] = 0.0
    # U[i, k] = 1 iff k >= i: row i of U @ X sums X over rows at-or-below i.
    upper = np.triu(np.ones((HEIGHT, HEIGHT), dtype=np.float32))
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(ring, name="ring_w"),
        numpy_helper.from_array(upper, name="upper_tri"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        # D = channel with a cell having >= 4 same-color 8-neighbors.
        onnx.helper.make_node("Conv", ["marked", "ring_w"], ["nb"], group=CHANNELS,
                              kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Sub", ["nb", "three"], ["nb4_raw"]),
        onnx.helper.make_node("Clip", ["nb4_raw"], ["nb4"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["nb4", "marked"], ["dense_cells"]),
        onnx.helper.make_node("ReduceSum", ["dense_cells"], ["dcnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["dcnt"], ["flag_d"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["marked"], ["cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["cnt"], ["has"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["has", "flag_d"], ["flag_c"]),
        # Flattened D and C masks.
        onnx.helper.make_node("Mul", ["marked", "flag_d"], ["d_sel"]),
        onnx.helper.make_node("ReduceSum", ["d_sel"], ["d2"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["marked", "flag_c"], ["c_sel"]),
        onnx.helper.make_node("ReduceSum", ["c_sel"], ["c2"], axes=[1], keepdims=1),
        # Shadow = strictly below the lowest D cell of the column.
        onnx.helper.make_node("MatMul", ["upper_tri", "d2"], ["atbelow_raw"]),
        onnx.helper.make_node("Clip", ["atbelow_raw"], ["atbelow"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "atbelow"], ["notbelow"]),
        onnx.helper.make_node("ReduceSum", ["d2"], ["col_d_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_d_raw"], ["col_d"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["input"], ["present_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["present_raw"], ["present"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["notbelow", "col_d"], ["shadow_cols"]),
        onnx.helper.make_node("Mul", ["shadow_cols", "present"], ["shadow"]),
        # Trigger columns: a C dot inside the shadow.
        onnx.helper.make_node("Mul", ["c2", "shadow"], ["c_in_shadow"]),
        onnx.helper.make_node("ReduceSum", ["c_in_shadow"], ["trig_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["trig_raw"], ["trig"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["trig", "shadow"], ["fill"]),
        # Compose: add fill on the C channel, knock it out of the background.
        onnx.helper.make_node("Mul", ["fill", "flag_c"], ["fill_c"]),
        onnx.helper.make_node("Mul", ["fill", "onehot_bg"], ["bg_del"]),
        onnx.helper.make_node("Add", ["input", "fill_c"], ["with_fill"]),
        onnx.helper.make_node("Sub", ["with_fill", "bg_del"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "chevron_shadow_column_fill", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> ChevronShadowResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = ChevronShadowResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_chevron_shadow_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return ChevronShadowResult(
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
    run_dir = args.work_dir / f"chevron_shadow_column_fill_{timestamp}"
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
