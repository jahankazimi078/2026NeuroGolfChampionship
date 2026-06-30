#!/usr/bin/env python3
"""Key-block-map ONNX templates: one block's cells name and color the blocks.

Rule family (task011): an 11x11 grid is split by full color-5 separators at
rows/cols 3 and 7 into 3x3 blocks of 3x3 cells. Every block holds 5 scattered
colored cells except one key block with exactly 4. The output keeps only the
separators plus, for each colored cell of the key block at local position
(a, b), block (a, b) filled entirely with that color. The key block is found
with a stride-4 counting convolution and an exact count==4 one-hot; the
per-color destination blocks come from coordinate sums and clip-window masks,
all dynamic inside the graph.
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
SEP_LINES = (3, 7)
CONV_OUT = (HEIGHT - 3) // 4 + 1  # stride-4 3x3 conv output extent


@dataclass
class KeyBlockMapResult:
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
    counts = {}
    for bi in range(3):
        for bj in range(3):
            counts[(bi, bj)] = int((grid[4 * bi : 4 * bi + 3, 4 * bj : 4 * bj + 3] != 0).sum())
    keys = [b for b, n in counts.items() if n == 4]
    if len(keys) != 1 or any(n != 5 for b, n in counts.items() if b != keys[0]):
        return None
    kr, kc = keys[0]
    key = grid[4 * kr : 4 * kr + 3, 4 * kc : 4 * kc + 3]
    if SEP_COLOR in key:
        return None
    pred = np.zeros_like(grid)
    for s in SEP_LINES:
        pred[s] = SEP_COLOR
        pred[:, s] = SEP_COLOR
    for a in range(3):
        for b in range(3):
            if key[a, b]:
                pred[4 * a : 4 * a + 3, 4 * b : 4 * b + 3] = key[a, b]
    return pred


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not an 11x11 separator grid with a unique 4-cell key block"
        if not np.array_equal(pred, o):
            return "output is not the key-block color map expansion"
    return None


def make_key_block_map_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    content_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    content_mask[0, 0, 0, 0] = 0.0
    content_mask[0, SEP_COLOR, 0, 0] = 0.0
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
        numpy_helper.from_array(content_mask, name="content_mask"),
        numpy_helper.from_array(sel_sep, name="sel_sep"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(seprows, name="seprows"),
        numpy_helper.from_array(sepcols, name="sepcols"),
        numpy_helper.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="ones3"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(
            4.0 * np.arange(CONV_OUT, dtype=np.float32).reshape(1, 1, CONV_OUT, 1), name="iota_b4r"
        ),
        numpy_helper.from_array(
            4.0 * np.arange(CONV_OUT, dtype=np.float32).reshape(1, 1, 1, CONV_OUT), name="iota_b4c"
        ),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "content_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["marked"], ["marker"], axes=[1], keepdims=1),
        # Per-block cell counts via a stride-4 counting convolution.
        onnx.helper.make_node("Conv", ["marker", "ones3"], ["blockcnt"], strides=[4, 4]),
        onnx.helper.make_node("Sub", ["blockcnt", "four"], ["bc_d"]),
        onnx.helper.make_node("Mul", ["bc_d", "bc_d"], ["bc_dsq"]),
        onnx.helper.make_node("Sub", ["one", "bc_dsq"], ["key_raw"]),
        onnx.helper.make_node("Relu", ["key_raw"], ["key_hot"]),
        # Key block origin (4*kr, 4*kc).
        onnx.helper.make_node("Mul", ["key_hot", "iota_b4r"], ["key_r4"]),
        onnx.helper.make_node("ReduceSum", ["key_r4"], ["kr4"], keepdims=1),
        onnx.helper.make_node("Mul", ["key_hot", "iota_b4c"], ["key_c4"]),
        onnx.helper.make_node("ReduceSum", ["key_c4"], ["kc4"], keepdims=1),
        # Key block window masks.
        onnx.helper.make_node("Sub", ["iota_r", "kr4"], ["kr_t"]),
        onnx.helper.make_node("Add", ["kr_t", "one"], ["kr_ge_raw"]),
        onnx.helper.make_node("Clip", ["kr_ge_raw"], ["kr_ge"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["three", "kr_t"], ["kr_le_raw"]),
        onnx.helper.make_node("Clip", ["kr_le_raw"], ["kr_le"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["kr_ge", "kr_le"], ["krow_mask"]),
        onnx.helper.make_node("Sub", ["iota_c", "kc4"], ["kc_t"]),
        onnx.helper.make_node("Add", ["kc_t", "one"], ["kc_ge_raw"]),
        onnx.helper.make_node("Clip", ["kc_ge_raw"], ["kc_ge"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["three", "kc_t"], ["kc_le_raw"]),
        onnx.helper.make_node("Clip", ["kc_le_raw"], ["kc_le"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["kc_ge", "kc_le"], ["kcol_mask"]),
        # Key block content; each channel holds at most one cell.
        onnx.helper.make_node("Mul", ["marked", "krow_mask"], ["key_rows"]),
        onnx.helper.make_node("Mul", ["key_rows", "kcol_mask"], ["key_content"]),
        onnx.helper.make_node("ReduceSum", ["key_content"], ["has_c"], axes=[2, 3], keepdims=1),
        # Per-channel local offsets a, b -> destination block origin (4a, 4b).
        onnx.helper.make_node("Mul", ["key_content", "iota_r"], ["kcr"]),
        onnx.helper.make_node("ReduceSum", ["kcr"], ["row_abs"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Mul", ["kr4", "has_c"], ["kr4_c"]),
        onnx.helper.make_node("Sub", ["row_abs", "kr4_c"], ["a_loc"]),
        onnx.helper.make_node("Mul", ["a_loc", "four"], ["dest_r"]),
        onnx.helper.make_node("Mul", ["key_content", "iota_c"], ["kcc"]),
        onnx.helper.make_node("ReduceSum", ["kcc"], ["col_abs"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Mul", ["kc4", "has_c"], ["kc4_c"]),
        onnx.helper.make_node("Sub", ["col_abs", "kc4_c"], ["b_loc"]),
        onnx.helper.make_node("Mul", ["b_loc", "four"], ["dest_c"]),
        # Destination block fill masks per channel.
        onnx.helper.make_node("Sub", ["iota_r", "dest_r"], ["dr_t"]),
        onnx.helper.make_node("Add", ["dr_t", "one"], ["dr_ge_raw"]),
        onnx.helper.make_node("Clip", ["dr_ge_raw"], ["dr_ge"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["three", "dr_t"], ["dr_le_raw"]),
        onnx.helper.make_node("Clip", ["dr_le_raw"], ["dr_le"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["dr_ge", "dr_le"], ["drow_raw"]),
        onnx.helper.make_node("Mul", ["drow_raw", "has_c"], ["drow_mask"]),
        onnx.helper.make_node("Sub", ["iota_c", "dest_c"], ["dc_t"]),
        onnx.helper.make_node("Add", ["dc_t", "one"], ["dc_ge_raw"]),
        onnx.helper.make_node("Clip", ["dc_ge_raw"], ["dc_ge"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["three", "dc_t"], ["dc_le_raw"]),
        onnx.helper.make_node("Clip", ["dc_le_raw"], ["dc_le"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["dc_ge", "dc_le"], ["dcol_mask"]),
        onnx.helper.make_node("Mul", ["drow_mask", "dcol_mask"], ["fills"]),
        # Separator lattice clipped to the active grid.
        onnx.helper.make_node("Add", ["seprows", "sepcols"], ["sep_sum"]),
        onnx.helper.make_node("Clip", ["sep_sum"], ["sep_flat"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["sep_flat", "present"], ["sep_grid"]),
        onnx.helper.make_node("Mul", ["sep_grid", "sel_sep"], ["sep_fg"]),
        onnx.helper.make_node("Add", ["fills", "sep_fg"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "key_block_map", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> KeyBlockMapResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = KeyBlockMapResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_key_block_map_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return KeyBlockMapResult(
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
    run_dir = args.work_dir / f"key_block_map_{timestamp}"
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
