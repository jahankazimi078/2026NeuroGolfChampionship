#!/usr/bin/env python3
"""Symmetry-repair ONNX templates: restore a corrupted block from 8-fold symmetry.

Rule family (task287-style): the grid is a square mosaic symmetric under the
full dihedral group (horizontal/vertical flips, 180 rotation, transpose and
its flips), except for one corrupted solid block. Each cell takes a vote over
its 8 orbit positions:
  stage 1: votes >= 5 resolve directly;
  stage 2: unresolved cells re-vote over stage-1 one-hots (handles orbits
           with half the cells corrupted);
  stage 3: remaining 4-4 ties resolve by excluding "corruption colors" -
           colors that were overruled somewhere in stage 1.
Flips about the dynamic grid size H use MatMul with the computed permutation
matrix relu(1 - (i + j - (H-1))^2); transpose is a static Transpose op (valid
because grids are square).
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
class SymmetryRepairResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def repair(i: np.ndarray) -> np.ndarray | None:
    X = np.stack([(i == c).astype(float) for c in range(10)])

    def votes_of(Y):
        T = Y.transpose(0, 2, 1)
        return sum([
            Y, Y[:, ::-1, :], Y[:, :, ::-1], Y[:, ::-1, ::-1],
            T, T[:, ::-1, :], T[:, :, ::-1], T[:, ::-1, ::-1],
        ])

    v1 = votes_of(X)
    out1 = np.clip(v1 - 4, 0, 1)
    resolved1 = np.clip(out1.sum(axis=0), 0, 1)
    u1 = 1 - resolved1
    overruled = X * (resolved1 - out1)
    corrupt = np.clip(overruled.reshape(10, -1).sum(axis=1), 0, 1).reshape(10, 1, 1)
    v2 = votes_of(out1)
    add2_raw = np.clip(v2 - 1, 0, 1) * u1
    amb2 = (add2_raw.sum(axis=0) > 1)
    add2 = add2_raw * (~amb2)
    out2 = out1 + add2
    u2 = 1 - np.clip(out2.sum(axis=0), 0, 1)
    add3 = np.clip(v1 - 3, 0, 1) * (1 - corrupt) * u2
    out = out2 + add3
    if not np.all(out.sum(axis=0) == 1):
        return None
    return np.argmax(out, axis=0)


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        if i.shape[0] != i.shape[1]:
            return "grid is not square"
        pred = repair(i)
        if pred is None:
            return "vote resolution is ambiguous"
        if not np.array_equal(pred, o):
            return "output is not an 8-fold symmetry repair"
    return None


def make_symmetry_repair_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    initializers = [
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Grid extent H (square grids) and the flip permutation matrix M.
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("Sub", ["grid_h", "one"], ["hm1"]),
        onnx.helper.make_node("Add", ["iota_r", "iota_c"], ["idx_sum"]),
        onnx.helper.make_node("Sub", ["idx_sum", "hm1"], ["m_off"]),
        onnx.helper.make_node("Mul", ["m_off", "m_off"], ["m_sq"]),
        onnx.helper.make_node("Sub", ["one", "m_sq"], ["m_raw"]),
        onnx.helper.make_node("Relu", ["m_raw"], ["M"]),
        # The 8 orbit images of the input.
        onnx.helper.make_node("Transpose", ["input"], ["xt"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("MatMul", ["M", "input"], ["x_ud"]),
        onnx.helper.make_node("MatMul", ["input", "M"], ["x_lr"]),
        onnx.helper.make_node("MatMul", ["x_ud", "M"], ["x_udlr"]),
        onnx.helper.make_node("MatMul", ["M", "xt"], ["xt_ud"]),
        onnx.helper.make_node("MatMul", ["xt", "M"], ["xt_lr"]),
        onnx.helper.make_node("MatMul", ["xt_ud", "M"], ["xt_udlr"]),
        # First-round votes.
        onnx.helper.make_node("Add", ["input", "x_ud"], ["v1a"]),
        onnx.helper.make_node("Add", ["x_lr", "x_udlr"], ["v1b"]),
        onnx.helper.make_node("Add", ["xt", "xt_ud"], ["v1c"]),
        onnx.helper.make_node("Add", ["xt_lr", "xt_udlr"], ["v1d"]),
        onnx.helper.make_node("Add", ["v1a", "v1b"], ["v1ab"]),
        onnx.helper.make_node("Add", ["v1c", "v1d"], ["v1cd"]),
        onnx.helper.make_node("Add", ["v1ab", "v1cd"], ["v1"]),
        onnx.helper.make_node("Sub", ["v1", "four"], ["o1_raw"]),
        onnx.helper.make_node("Clip", ["o1_raw"], ["out1"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["out1"], ["res1_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["res1_raw"], ["res1"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "res1"], ["u1"]),
        # Corruption colors: input colors overruled by round-1 resolution.
        onnx.helper.make_node("Sub", ["res1", "out1"], ["lost"]),
        onnx.helper.make_node("Mul", ["input", "lost"], ["overruled"]),
        onnx.helper.make_node("ReduceSum", ["overruled"], ["corr_raw"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["corr_raw"], ["corrupt"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "corrupt"], ["not_corrupt"]),
        # Second-round votes over resolved one-hots.
        onnx.helper.make_node("Transpose", ["out1"], ["yt"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("MatMul", ["M", "out1"], ["y_ud"]),
        onnx.helper.make_node("MatMul", ["out1", "M"], ["y_lr"]),
        onnx.helper.make_node("MatMul", ["y_ud", "M"], ["y_udlr"]),
        onnx.helper.make_node("MatMul", ["M", "yt"], ["yt_ud"]),
        onnx.helper.make_node("MatMul", ["yt", "M"], ["yt_lr"]),
        onnx.helper.make_node("MatMul", ["yt_ud", "M"], ["yt_udlr"]),
        onnx.helper.make_node("Add", ["out1", "y_ud"], ["v2a"]),
        onnx.helper.make_node("Add", ["y_lr", "y_udlr"], ["v2b"]),
        onnx.helper.make_node("Add", ["yt", "yt_ud"], ["v2c"]),
        onnx.helper.make_node("Add", ["yt_lr", "yt_udlr"], ["v2d"]),
        onnx.helper.make_node("Add", ["v2a", "v2b"], ["v2ab"]),
        onnx.helper.make_node("Add", ["v2c", "v2d"], ["v2cd"]),
        onnx.helper.make_node("Add", ["v2ab", "v2cd"], ["v2"]),
        onnx.helper.make_node("Sub", ["v2", "one"], ["a2_raw"]),
        onnx.helper.make_node("Clip", ["a2_raw"], ["a2_clip"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["a2_clip", "u1"], ["add2_raw"]),
        onnx.helper.make_node("ReduceSum", ["add2_raw"], ["a2_sum"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["a2_sum", "one"], ["a2_over"]),
        onnx.helper.make_node("Clip", ["a2_over"], ["a2_amb"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "a2_amb"], ["a2_ok"]),
        onnx.helper.make_node("Mul", ["add2_raw", "a2_ok"], ["add2"]),
        onnx.helper.make_node("Add", ["out1", "add2"], ["out2"]),
        onnx.helper.make_node("ReduceSum", ["out2"], ["res2_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["res2_raw"], ["res2"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "res2"], ["u2"]),
        # Third round: 4-4 ties resolved by excluding corruption colors.
        onnx.helper.make_node("Sub", ["v1", "three"], ["a3_raw"]),
        onnx.helper.make_node("Clip", ["a3_raw"], ["a3_clip"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["a3_clip", "not_corrupt"], ["a3_nc"]),
        onnx.helper.make_node("Mul", ["a3_nc", "u2"], ["add3"]),
        onnx.helper.make_node("Add", ["out2", "add3"], ["resolved"]),
        onnx.helper.make_node("Mul", ["resolved", "present"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "symmetry_repair", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> SymmetryRepairResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = SymmetryRepairResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_symmetry_repair_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return SymmetryRepairResult(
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
    run_dir = args.work_dir / f"symmetry_repair_{timestamp}"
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
