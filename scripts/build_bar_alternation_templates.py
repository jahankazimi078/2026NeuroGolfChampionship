#!/usr/bin/env python3
"""Bar-alternation ONNX templates: stripe the middle row of 3-tall bars.

Rule family (task085-style): every nonzero shape is a solid horizontal bar
exactly 3 rows tall (odd width, any color; different-color bars may touch).
On each bar's middle row, cells at odd offset from the bar's left edge become
color 0, giving a c,0,c,0,...,c pattern anchored at the left edge.

Implementation works on the scalar color plane v = sum_c c*X_c (1,1,30,30):
  same-color neighbor tests via relu(1 - (v - shift(v))^2);
  mid  = nz & same-above & same-below       (middle row of a bar);
  sL   = same color as left neighbor        (run connectivity);
  le   = mid & ~sL                          (left edge of a middle row);
  even-parity set E grows from le by distance doubling (2,4,8,16), each jump
  gated by run-connectivity masks R2/R4/R8/R16 = sL & shift(sL) chains so the
  wave never crosses a gap or a color change;
  odd  = shift1(E) & sL  -> cleared to color 0 in the output one-hot.
All shifts are 3x3 single-tap convolutions reused across dilations 1/2/4/8/16.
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
class BarAlternationResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def _shift_right(x: np.ndarray, d: int) -> np.ndarray:
    out = np.zeros_like(x)
    out[:, d:] = x[:, :-d]
    return out


def _shift_down(x: np.ndarray, d: int) -> np.ndarray:
    out = np.zeros_like(x)
    out[d:, :] = x[:-d, :]
    return out


def _shift_up(x: np.ndarray, d: int) -> np.ndarray:
    out = np.zeros_like(x)
    out[:-d, :] = x[d:, :]
    return out


def alternate(i: np.ndarray) -> np.ndarray | None:
    """Numpy mirror of the ONNX graph; returns None if parity waves collide."""
    v = i.astype(np.float64)
    nz = np.clip(v, 0.0, 1.0)
    d_up = v - _shift_down(v, 1)
    d_dn = v - _shift_up(v, 1)
    mid = nz * np.maximum(1.0 - d_up * d_up - d_dn * d_dn, 0.0)
    d_lf = v - _shift_right(v, 1)
    same_left = np.maximum(1.0 - d_lf * d_lf, 0.0)
    left_edge = mid - mid * same_left
    r2 = same_left * _shift_right(same_left, 1)
    r4 = r2 * _shift_right(r2, 2)
    r8 = r4 * _shift_right(r4, 4)
    r16 = r8 * _shift_right(r8, 8)
    even = left_edge
    for dist, gate in ((2, r2), (4, r4), (8, r8), (16, r16)):
        even = even + _shift_right(even, dist) * gate
    if even.max() > 1.0:
        return None
    odd = _shift_right(even, 1) * same_left
    return (v * (1.0 - odd)).astype(int)


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        if i.shape[0] > HEIGHT or i.shape[1] > WIDTH:
            return "grid exceeds 30x30"
        pred = alternate(i)
        if pred is None:
            return "parity propagation is ambiguous"
        if not np.array_equal(pred, o):
            return "output is not a middle-row bar alternation"
    return None


def make_bar_alternation_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    w_value = np.arange(CHANNELS, dtype=np.float32).reshape(1, CHANNELS, 1, 1)
    w_right = np.zeros((1, 1, 3, 3), dtype=np.float32)
    w_right[0, 0, 1, 0] = 1.0  # output[r, c] = x[r, c - d] with dilation d
    w_down = np.zeros((1, 1, 3, 3), dtype=np.float32)
    w_down[0, 0, 0, 1] = 1.0  # output[r, c] = x[r - d, c]
    w_up = np.zeros((1, 1, 3, 3), dtype=np.float32)
    w_up[0, 0, 2, 1] = 1.0  # output[r, c] = x[r + d, c]
    w_ch0 = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    w_ch0[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(w_value, name="w_value"),
        numpy_helper.from_array(w_right, name="w_right"),
        numpy_helper.from_array(w_down, name="w_down"),
        numpy_helper.from_array(w_up, name="w_up"),
        numpy_helper.from_array(w_ch0, name="w_ch0"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]

    def shift(src: str, dst: str, weight: str, d: int) -> onnx.NodeProto:
        return onnx.helper.make_node(
            "Conv", [src, weight], [dst], dilations=[d, d], pads=[d, d, d, d]
        )

    nodes = [
        # Scalar color plane and nonzero mask.
        onnx.helper.make_node("Conv", ["input", "w_value"], ["v"]),
        onnx.helper.make_node("Clip", ["v"], ["nz"], min=0.0, max=1.0),
        # mid: cell matches both vertical neighbors (middle row of a 3-tall bar).
        shift("v", "v_up", "w_down", 1),
        shift("v", "v_dn", "w_up", 1),
        onnx.helper.make_node("Sub", ["v", "v_up"], ["d_up"]),
        onnx.helper.make_node("Mul", ["d_up", "d_up"], ["d_up2"]),
        onnx.helper.make_node("Sub", ["v", "v_dn"], ["d_dn"]),
        onnx.helper.make_node("Mul", ["d_dn", "d_dn"], ["d_dn2"]),
        onnx.helper.make_node("Add", ["d_up2", "d_dn2"], ["d_vert"]),
        onnx.helper.make_node("Sub", ["one", "d_vert"], ["mid_raw"]),
        onnx.helper.make_node("Relu", ["mid_raw"], ["mid_pos"]),
        onnx.helper.make_node("Mul", ["mid_pos", "nz"], ["mid"]),
        # sL: same color as the left neighbor (run connectivity step).
        shift("v", "v_lf", "w_right", 1),
        onnx.helper.make_node("Sub", ["v", "v_lf"], ["d_lf"]),
        onnx.helper.make_node("Mul", ["d_lf", "d_lf"], ["d_lf2"]),
        onnx.helper.make_node("Sub", ["one", "d_lf2"], ["sl_raw"]),
        onnx.helper.make_node("Relu", ["sl_raw"], ["sl"]),
        # Left edge of each middle row.
        onnx.helper.make_node("Mul", ["mid", "sl"], ["mid_sl"]),
        onnx.helper.make_node("Sub", ["mid", "mid_sl"], ["le"]),
        # Run-connectivity gates over distances 2/4/8/16.
        shift("sl", "sl_s1", "w_right", 1),
        onnx.helper.make_node("Mul", ["sl", "sl_s1"], ["r2"]),
        shift("r2", "r2_s2", "w_right", 2),
        onnx.helper.make_node("Mul", ["r2", "r2_s2"], ["r4"]),
        shift("r4", "r4_s4", "w_right", 4),
        onnx.helper.make_node("Mul", ["r4", "r4_s4"], ["r8"]),
        shift("r8", "r8_s8", "w_right", 8),
        onnx.helper.make_node("Mul", ["r8", "r8_s8"], ["r16"]),
        # Even-parity wave from each left edge, distance doubling.
        shift("le", "e0_s", "w_right", 2),
        onnx.helper.make_node("Mul", ["e0_s", "r2"], ["g1"]),
        onnx.helper.make_node("Add", ["le", "g1"], ["e1"]),
        shift("e1", "e1_s", "w_right", 4),
        onnx.helper.make_node("Mul", ["e1_s", "r4"], ["g2"]),
        onnx.helper.make_node("Add", ["e1", "g2"], ["e2"]),
        shift("e2", "e2_s", "w_right", 8),
        onnx.helper.make_node("Mul", ["e2_s", "r8"], ["g3"]),
        onnx.helper.make_node("Add", ["e2", "g3"], ["e3"]),
        shift("e3", "e3_s", "w_right", 16),
        onnx.helper.make_node("Mul", ["e3_s", "r16"], ["g4"]),
        onnx.helper.make_node("Add", ["e3", "g4"], ["e4"]),
        # Odd-offset middle-row cells -> recolor to 0.
        shift("e4", "e4_s", "w_right", 1),
        onnx.helper.make_node("Mul", ["e4_s", "sl"], ["odd"]),
        onnx.helper.make_node("Sub", ["one", "odd"], ["not_odd"]),
        onnx.helper.make_node("Mul", ["input", "not_odd"], ["keep"]),
        onnx.helper.make_node("Conv", ["odd", "w_ch0"], ["add0"]),
        onnx.helper.make_node("Add", ["keep", "add0"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "bar_alternation", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> BarAlternationResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = BarAlternationResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_bar_alternation_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return BarAlternationResult(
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
    run_dir = args.work_dir / f"bar_alternation_{timestamp}"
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
