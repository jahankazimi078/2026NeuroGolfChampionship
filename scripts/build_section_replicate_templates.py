#!/usr/bin/env python3
"""Section-replication ONNX templates (task306).

Rule family: the grid (H=19, W in {9,19,29}) is divided by full color-4
lines at row 9 and cols 9/19 into equal 9x9 sections. The union (nonzero
overlay) of all sections' content is copied into every section; the 4-lines
stay. Section positions are static, so the union/tile step is a pair of
constant MatMuls with a same-intra-section-offset incidence matrix; only the
active extent (W varies) is dynamic via the present mask.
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
SECTION = 9
PITCH = 10
LINE_COLOR = 4


@dataclass
class SectionReplicateResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    height, width = grid.shape
    if height != 2 * SECTION + 1 or width not in (9, 19, 29):
        return None
    row_lines = [r for r in range(height) if (grid[r] == LINE_COLOR).all()]
    col_lines = [c for c in range(width) if (grid[:, c] == LINE_COLOR).all()]
    if row_lines != [SECTION] or col_lines != [SECTION * (k + 1) + k for k in range((width - SECTION) // PITCH)]:
        return None
    row_starts = [0, PITCH]
    col_starts = list(range(0, width, PITCH))
    acc = np.zeros((SECTION, SECTION), dtype=grid.dtype)
    for a in row_starts:
        for c in col_starts:
            sec = grid[a : a + SECTION, c : c + SECTION]
            conflict = (acc != 0) & (sec != 0) & (acc != sec)
            if conflict.any():
                return None
            acc = np.where(acc == 0, sec, acc)
    out = grid.copy()
    for a in row_starts:
        for c in col_starts:
            out[a : a + SECTION, c : c + SECTION] = acc
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = None if i.shape != o.shape else predict(i)
        if pred is None:
            return "not a 4-line 9x9 section grid"
        if not np.array_equal(pred, o):
            return "output is not the section-union replication"
    return None


def make_section_replicate_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    def same_offset_matrix(limit: int) -> np.ndarray:
        mat = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        for i in range(limit):
            if i % PITCH == SECTION:
                continue
            for j in range(limit):
                if j % PITCH == SECTION:
                    continue
                if i % PITCH == j % PITCH:
                    mat[i, j] = 1.0
        return mat

    line_mask = np.zeros((1, 1, HEIGHT, WIDTH), dtype=np.float32)
    line_mask[0, 0, SECTION, :] = 1.0
    line_mask[0, 0, :, SECTION] = 1.0
    line_mask[0, 0, :, 2 * PITCH + SECTION - PITCH] = 1.0  # col 19
    not_line = 1.0 - line_mask
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    onehot_line = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_line[0, LINE_COLOR, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(same_offset_matrix(2 * PITCH - 1), name="m_rows"),
        numpy_helper.from_array(same_offset_matrix(3 * PITCH - 1), name="m_cols"),
        numpy_helper.from_array(line_mask, name="line_mask"),
        numpy_helper.from_array(not_line, name="not_line"),
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(onehot_line, name="onehot_line"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["present", "not_line"], ["sec_mask"]),
        # Nonzero section content only (channel 0 dropped before the union).
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("Mul", ["marked", "sec_mask"], ["content"]),
        # Union over sections with the same intra-section offset, tiled back.
        onnx.helper.make_node("MatMul", ["m_rows", "content"], ["row_mix"]),
        onnx.helper.make_node("MatMul", ["row_mix", "m_cols"], ["mix"]),
        onnx.helper.make_node("Clip", ["mix"], ["acc"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["acc", "sec_mask"], ["fg"]),
        # Separator lines and background channel.
        onnx.helper.make_node("Mul", ["line_mask", "present"], ["line_cells"]),
        onnx.helper.make_node("Mul", ["line_cells", "onehot_line"], ["line_chan"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["sec_mask", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_chan"]),
        onnx.helper.make_node("Add", ["fg", "line_chan"], ["fg_lines"]),
        onnx.helper.make_node("Add", ["fg_lines", "bg_chan"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "section_replicate", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> SectionReplicateResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = SectionReplicateResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_section_replicate_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return SectionReplicateResult(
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
    run_dir = args.work_dir / f"section_replicate_{timestamp}"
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
