#!/usr/bin/env python3
"""Symmetry-recover dynamic-crop ONNX templates (task400).

Rule family: a fixed 24x24 grid carries an 8-fold-symmetric pattern hidden
under one solid 5x5 block of color 1. The repaired values come from the 8
dihedral transforms (constant flip MatMuls + Transpose) applied to the
corrupt-masked input; votes are unanimous, so a Clip of the summed donor
counts is the exact one-hot. Output = the repaired 5x5 crop at the block's
bbox, translated to the origin with computed shift matrices. CROP task: the
harness compares the full one-hot tensor at >0, so every channel is masked
to zero outside the 5x5 output extent.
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
GRID = 24
BLOCK = 5
CORRUPT_COLOR = 1
BIG_POS = 100.0


@dataclass
class SymmetryCropResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def transforms(x: np.ndarray) -> tuple[np.ndarray, ...]:
    return (x, x[::-1], x[:, ::-1], x[::-1, ::-1], x.T, x.T[::-1], x.T[:, ::-1], x.T[::-1, ::-1])


def predict(grid: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray | None:
    if grid.shape != (GRID, GRID):
        return None
    mask = grid == CORRUPT_COLOR
    if not mask.any():
        return None
    rs, cs = np.where(mask)
    h, w = rs.max() - rs.min() + 1, cs.max() - cs.min() + 1
    if (h, w) != (BLOCK, BLOCK) or mask.sum() != BLOCK * BLOCK or out_shape != (BLOCK, BLOCK):
        return None
    counts = np.zeros((CHANNELS,) + grid.shape)
    for img, valid in zip(transforms(grid), transforms(~mask)):
        for color in range(CHANNELS):
            counts[color] += (img == color) * valid
    # The ONNX graph uses clip(counts), which is exact only for unanimous votes.
    voters = (counts > 0).sum(axis=0)
    if (voters[rs.min() : rs.max() + 1, cs.min() : cs.max() + 1] != 1).any():
        return None
    rep = counts.argmax(axis=0)
    return rep[rs.min() : rs.max() + 1, cs.min() : cs.max() + 1]


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = predict(i, o.shape)
        if pred is None:
            return "not a 24x24 unanimous symmetry-repair crop instance"
        if not np.array_equal(pred, o):
            return "output is not the symmetry-repaired block crop"
    return None


def make_symmetry_crop_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    flip = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for i in range(GRID):
        flip[i, GRID - 1 - i] = 1.0
    sel_corrupt = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_corrupt[0, CORRUPT_COLOR, 0, 0] = 1.0
    extent = np.zeros((1, 1, HEIGHT, WIDTH), dtype=np.float32)
    extent[0, 0, :BLOCK, :BLOCK] = 1.0
    iota_r = np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1)
    iota_c = np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH)
    initializers = [
        numpy_helper.from_array(flip, name="flip"),
        numpy_helper.from_array(sel_corrupt, name="sel_corrupt"),
        numpy_helper.from_array(extent, name="extent"),
        numpy_helper.from_array(iota_r, name="iota_r"),
        numpy_helper.from_array(iota_c, name="iota_c"),
        numpy_helper.from_array(iota_c - iota_r, name="ci_diff"),
        numpy_helper.from_array(iota_r - iota_c, name="ic_diff"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG_POS, dtype=np.float32), name="big_pos"),
    ]
    nodes = [
        # Corrupt-block mask and the donor-visible input.
        onnx.helper.make_node("Mul", ["input", "sel_corrupt"], ["corrupt_marked"]),
        onnx.helper.make_node("ReduceSum", ["corrupt_marked"], ["m1"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "m1"], ["valid"]),
        onnx.helper.make_node("Mul", ["input", "valid"], ["xv"]),
        # Sum over the 8 dihedral transforms: (1 + Fr.)(xv + xv^T)(1 + .Fc).
        onnx.helper.make_node("Transpose", ["xv"], ["xvt"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("Add", ["xv", "xvt"], ["pair"]),
        onnx.helper.make_node("MatMul", ["flip", "pair"], ["pair_flipped"]),
        onnx.helper.make_node("Add", ["pair", "pair_flipped"], ["quad"]),
        onnx.helper.make_node("MatMul", ["quad", "flip"], ["quad_flipped"]),
        onnx.helper.make_node("Add", ["quad", "quad_flipped"], ["counts"]),
        # Block bbox origin from the corrupt mask projections.
        onnx.helper.make_node("ReduceSum", ["m1"], ["row_prof_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_prof_raw"], ["row_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_prof", "iota_r"], ["row_pos"]),
        onnx.helper.make_node("Sub", ["one", "row_prof"], ["row_inv"]),
        onnx.helper.make_node("Mul", ["row_inv", "big_pos"], ["row_pen"]),
        onnx.helper.make_node("Add", ["row_pos", "row_pen"], ["row_masked"]),
        onnx.helper.make_node("ReduceMin", ["row_masked"], ["r_min"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["m1"], ["col_prof_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_prof_raw"], ["col_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["col_prof", "iota_c"], ["col_pos"]),
        onnx.helper.make_node("Sub", ["one", "col_prof"], ["col_inv"]),
        onnx.helper.make_node("Mul", ["col_inv", "big_pos"], ["col_pen"]),
        onnx.helper.make_node("Add", ["col_pos", "col_pen"], ["col_masked"]),
        onnx.helper.make_node("ReduceMin", ["col_masked"], ["c_min"], keepdims=1),
        # Translate the bbox to the origin: T_r[i,j] = 1 iff j = i + r_min.
        onnx.helper.make_node("Sub", ["ci_diff", "r_min"], ["tr_d"]),
        onnx.helper.make_node("Mul", ["tr_d", "tr_d"], ["tr_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tr_dsq"], ["tr_raw"]),
        onnx.helper.make_node("Relu", ["tr_raw"], ["t_rows"]),
        onnx.helper.make_node("Sub", ["ic_diff", "c_min"], ["tc_d"]),
        onnx.helper.make_node("Mul", ["tc_d", "tc_d"], ["tc_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tc_dsq"], ["tc_raw"]),
        onnx.helper.make_node("Relu", ["tc_raw"], ["t_cols"]),
        onnx.helper.make_node("MatMul", ["t_rows", "counts"], ["shifted_r"]),
        onnx.helper.make_node("MatMul", ["shifted_r", "t_cols"], ["moved"]),
        # Unanimous votes -> clip is the exact one-hot; zero outside the crop.
        onnx.helper.make_node("Clip", ["moved"], ["onehot"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["onehot", "extent"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "symmetry_crop", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> SymmetryCropResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = SymmetryCropResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_symmetry_crop_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return SymmetryCropResult(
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
    run_dir = args.work_dir / f"symmetry_crop_{timestamp}"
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
