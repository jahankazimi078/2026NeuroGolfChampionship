#!/usr/bin/env python3
"""Border-count upscale ONNX templates: kron-upscale by border-color count + corner rays.

Rule family (task107): the 5x5 input holds 4x4 content plus a border strip
(column 4 rows 0..4 and row 4 cols 0..3, 9 cells, never background). The scale
is s = (number of distinct border colors) + 1, and the output (5s x 5s) is the
whole input Kronecker-upscaled by s, with color-2 diagonal rays running outward
from the four corners of the upscaled content bounding box to the edge of the
4s x 4s content area. The upscale gather matrices G[i,j] = 1 iff j == i // s
are built dynamically with an int64 Div, and the rays via index-grid
arithmetic (relu one-hots on i-j / i+j plus clip step gates).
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
RAY_COLOR = 2
BORDER_CELLS = [(r, 4) for r in range(5)] + [(4, c) for c in range(4)]


@dataclass
class BorderCountUpscaleResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    if grid.shape != (5, 5):
        return None
    border = [grid[r, c] for r, c in BORDER_CELLS]
    if 0 in border:
        return None
    s = len(set(border)) + 1
    if 5 * s > HEIGHT:
        return None
    out = np.kron(grid, np.ones((s, s), dtype=grid.dtype))
    content = grid[:4, :4]
    rs, cs = np.where(content != 0)
    if len(rs) == 0:
        return None
    r0s, c0s = rs.min() * s, cs.min() * s
    r1e, c1e = (rs.max() + 1) * s - 1, (cs.max() + 1) * s - 1
    n4 = 4 * s
    for k in range(1, n4):
        for i, j in ((r0s - k, c0s - k), (r0s - k, c1e + k), (r1e + k, c0s - k), (r1e + k, c1e + k)):
            if 0 <= i < n4 and 0 <= j < n4:
                if out[i, j] != 0:
                    return None  # rays must only paint background
                out[i, j] = RAY_COLOR
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = predict(i)
        if pred is None:
            return "not a 5x5 border-count upscale instance"
        if pred.shape != o.shape or not np.array_equal(pred, o):
            return "output is not the border-count kron upscale with corner rays"
    return None


def make_border_count_upscale_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    paint_vec = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    paint_vec[0, 0, 0, 0] = -1.0
    paint_vec[0, RAY_COLOR, 0, 0] = 1.0
    pick4_col = np.zeros((HEIGHT, 1), dtype=np.float32)
    pick4_col[4, 0] = 1.0
    pick4_row = np.zeros((1, WIDTH), dtype=np.float32)
    pick4_row[0, 4] = 1.0
    ones05_row = np.zeros((1, WIDTH), dtype=np.float32)
    ones05_row[0, :5] = 1.0
    keep03_col = np.zeros((HEIGHT, 1), dtype=np.float32)
    keep03_col[:4, 0] = 1.0
    keep03_row = np.zeros((1, WIDTH), dtype=np.float32)
    keep03_row[0, :4] = 1.0
    initializers = [
        numpy_helper.from_array(paint_vec, name="paint_vec"),
        numpy_helper.from_array(pick4_col, name="pick4_col"),
        numpy_helper.from_array(pick4_row, name="pick4_row"),
        numpy_helper.from_array(ones05_row, name="ones05_row"),
        numpy_helper.from_array(keep03_col, name="keep03_col"),
        numpy_helper.from_array(keep03_row, name="keep03_row"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.int64).reshape(HEIGHT, 1), name="iota_r_i"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
        numpy_helper.from_array(np.asarray(BIG_POS, dtype=np.float32), name="big_pos"),
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="sl_starts"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="sl_ends"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="sl_axes"),
    ]
    nodes = [
        # Scale s = 1 + number of distinct border colors (border cells are never 0,
        # so channel 0 contributes nothing). Border = col 4 rows 0..4 + row 4 cols
        # 0..3, counted per channel with small matmuls instead of a full-grid mask.
        onnx.helper.make_node("MatMul", ["input", "pick4_col"], ["col4"]),
        onnx.helper.make_node("MatMul", ["ones05_row", "col4"], ["cnt_col"]),
        onnx.helper.make_node("MatMul", ["pick4_row", "input"], ["row4"]),
        onnx.helper.make_node("MatMul", ["row4", "keep03_col"], ["cnt_row"]),
        onnx.helper.make_node("Add", ["cnt_col", "cnt_row"], ["bcnt"]),
        onnx.helper.make_node("Clip", ["bcnt"], ["bpres"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["bpres"], ["ncolors"], keepdims=1),
        onnx.helper.make_node("Add", ["ncolors", "one"], ["s_f"]),
        onnx.helper.make_node("Cast", ["s_f"], ["s_i"], to=onnx.TensorProto.INT64),
        # Row gather G[i,j] = 1 iff j == i // s (rows beyond 5s map to zero padding).
        onnx.helper.make_node("Div", ["iota_r_i", "s_i"], ["qr_i"]),
        onnx.helper.make_node("Cast", ["qr_i"], ["qr"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Sub", ["qr", "iota_c"], ["gr_d"]),
        onnx.helper.make_node("Mul", ["gr_d", "gr_d"], ["gr_dsq"]),
        onnx.helper.make_node("Sub", ["one", "gr_dsq"], ["gr_raw"]),
        onnx.helper.make_node("Relu", ["gr_raw"], ["g_rows"]),
        # Column gather (transposed) Gt[k,j] = 1 iff k == j // s.
        onnx.helper.make_node("Transpose", ["g_rows"], ["g_cols"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("MatMul", ["g_rows", "input"], ["up_rows"]),
        onnx.helper.make_node("MatMul", ["up_rows", "g_cols"], ["kron"]),
        # Bounding box of the nonzero 4x4 content.
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Slice", ["input", "sl_starts", "sl_ends", "sl_axes"], ["ch0"]),
        onnx.helper.make_node("Sub", ["present", "ch0"], ["nzall"]),
        # Row/col profiles of the nonzero 4x4 content: matmul against cols/rows
        # 0..3, then mask away the border row/col 4 contamination.
        onnx.helper.make_node("MatMul", ["nzall", "keep03_col"], ["rprof_raw"]),
        onnx.helper.make_node("Clip", ["rprof_raw"], ["rprof_c"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["rprof_c", "keep03_col"], ["rprof"]),
        onnx.helper.make_node("Mul", ["rprof", "iota_r"], ["rpos"]),
        onnx.helper.make_node("ReduceMax", ["rpos"], ["r_max"], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "rprof"], ["rinv"]),
        onnx.helper.make_node("Mul", ["rinv", "big_pos"], ["rpen"]),
        onnx.helper.make_node("Add", ["rpos", "rpen"], ["rmasked"]),
        onnx.helper.make_node("ReduceMin", ["rmasked"], ["r_min"], keepdims=1),
        onnx.helper.make_node("MatMul", ["keep03_row", "nzall"], ["cprof_raw"]),
        onnx.helper.make_node("Clip", ["cprof_raw"], ["cprof_c"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["cprof_c", "keep03_row"], ["cprof"]),
        onnx.helper.make_node("Mul", ["cprof", "iota_c"], ["cpos"]),
        onnx.helper.make_node("ReduceMax", ["cpos"], ["c_max"], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "cprof"], ["cinv"]),
        onnx.helper.make_node("Mul", ["cinv", "big_pos"], ["cpen"]),
        onnx.helper.make_node("Add", ["cpos", "cpen"], ["cmasked"]),
        onnx.helper.make_node("ReduceMin", ["cmasked"], ["c_min"], keepdims=1),
        # Corners of the upscaled bbox and the content-area extent 4s.
        onnx.helper.make_node("Mul", ["r_min", "s_f"], ["r0s"]),
        onnx.helper.make_node("Mul", ["c_min", "s_f"], ["c0s"]),
        onnx.helper.make_node("Add", ["r_max", "one"], ["r_max1"]),
        onnx.helper.make_node("Mul", ["r_max1", "s_f"], ["r1e1"]),
        onnx.helper.make_node("Sub", ["r1e1", "one"], ["r1e"]),
        onnx.helper.make_node("Add", ["c_max", "one"], ["c_max1"]),
        onnx.helper.make_node("Mul", ["c_max1", "s_f"], ["c1e1"]),
        onnx.helper.make_node("Sub", ["c1e1", "one"], ["c1e"]),
        onnx.helper.make_node("Mul", ["four", "s_f"], ["n4"]),
        # Step gates: i < r0s, j < c0s, i > r1e, i <= 4s-1, j <= 4s-1.
        onnx.helper.make_node("Sub", ["r0s", "iota_r"], ["g_top_raw"]),
        onnx.helper.make_node("Clip", ["g_top_raw"], ["g_top"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["c0s", "iota_c"], ["g_left_raw"]),
        onnx.helper.make_node("Clip", ["g_left_raw"], ["g_left"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["iota_r", "r1e"], ["g_bot_raw"]),
        onnx.helper.make_node("Clip", ["g_bot_raw"], ["g_bot"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["n4", "iota_r"], ["g_rin_raw"]),
        onnx.helper.make_node("Clip", ["g_rin_raw"], ["g_rin"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["n4", "iota_c"], ["g_cin_raw"]),
        onnx.helper.make_node("Clip", ["g_cin_raw"], ["g_cin"], min=0.0, max=1.0),
        # Diagonal index grids.
        onnx.helper.make_node("Sub", ["iota_r", "iota_c"], ["dmm"]),
        onnx.helper.make_node("Add", ["iota_r", "iota_c"], ["dpp"]),
        # Top-left ray: i - j == r0s - c0s, i < r0s (j < c0s implied).
        onnx.helper.make_node("Sub", ["r0s", "c0s"], ["t_tl"]),
        onnx.helper.make_node("Sub", ["dmm", "t_tl"], ["e_tl"]),
        onnx.helper.make_node("Mul", ["e_tl", "e_tl"], ["e_tl_sq"]),
        onnx.helper.make_node("Sub", ["one", "e_tl_sq"], ["eq_tl_raw"]),
        onnx.helper.make_node("Relu", ["eq_tl_raw"], ["eq_tl"]),
        onnx.helper.make_node("Mul", ["eq_tl", "g_top"], ["ray_tl"]),
        # Top-right ray: i + j == r0s + c1e, i < r0s, j <= 4s-1.
        onnx.helper.make_node("Add", ["r0s", "c1e"], ["t_tr"]),
        onnx.helper.make_node("Sub", ["dpp", "t_tr"], ["e_tr"]),
        onnx.helper.make_node("Mul", ["e_tr", "e_tr"], ["e_tr_sq"]),
        onnx.helper.make_node("Sub", ["one", "e_tr_sq"], ["eq_tr_raw"]),
        onnx.helper.make_node("Relu", ["eq_tr_raw"], ["eq_tr"]),
        onnx.helper.make_node("Mul", ["eq_tr", "g_top"], ["tr_part"]),
        onnx.helper.make_node("Mul", ["tr_part", "g_cin"], ["ray_tr"]),
        # Bottom-left ray: i + j == r1e + c0s, j < c0s, i <= 4s-1.
        onnx.helper.make_node("Add", ["r1e", "c0s"], ["t_bl"]),
        onnx.helper.make_node("Sub", ["dpp", "t_bl"], ["e_bl"]),
        onnx.helper.make_node("Mul", ["e_bl", "e_bl"], ["e_bl_sq"]),
        onnx.helper.make_node("Sub", ["one", "e_bl_sq"], ["eq_bl_raw"]),
        onnx.helper.make_node("Relu", ["eq_bl_raw"], ["eq_bl"]),
        onnx.helper.make_node("Mul", ["eq_bl", "g_left"], ["bl_part"]),
        onnx.helper.make_node("Mul", ["bl_part", "g_rin"], ["ray_bl"]),
        # Bottom-right ray: i - j == r1e - c1e, i > r1e, i <= 4s-1, j <= 4s-1.
        onnx.helper.make_node("Sub", ["r1e", "c1e"], ["t_br"]),
        onnx.helper.make_node("Sub", ["dmm", "t_br"], ["e_br"]),
        onnx.helper.make_node("Mul", ["e_br", "e_br"], ["e_br_sq"]),
        onnx.helper.make_node("Sub", ["one", "e_br_sq"], ["eq_br_raw"]),
        onnx.helper.make_node("Relu", ["eq_br_raw"], ["eq_br"]),
        onnx.helper.make_node("Mul", ["eq_br", "g_bot"], ["br_part"]),
        onnx.helper.make_node("Mul", ["br_part", "g_rin"], ["br_part2"]),
        onnx.helper.make_node("Mul", ["br_part2", "g_cin"], ["ray_br"]),
        # Paint rays: rays land only on background cells (verified by detect_rule),
        # so move the one-hot from channel 0 to channel 2.
        onnx.helper.make_node("Sum", ["ray_tl", "ray_tr", "ray_bl", "ray_br"], ["ray"]),
        onnx.helper.make_node("Mul", ["ray", "paint_vec"], ["paint"]),
        onnx.helper.make_node("Add", ["kron", "paint"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "border_count_upscale", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> BorderCountUpscaleResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = BorderCountUpscaleResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_border_count_upscale_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return BorderCountUpscaleResult(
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
    run_dir = args.work_dir / f"border_count_upscale_{timestamp}"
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
