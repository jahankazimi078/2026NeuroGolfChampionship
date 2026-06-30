#!/usr/bin/env python3
"""Tail-slide-attach ONNX templates.

Rule family (task234): two solid rectangles of different colors; one of them
(B) has a 1-wide tail pointing at the other (A). B's body translates along the
tail direction by the tail length (ending flush against A) and the tail
disappears; A stays put.

Per channel, the body is the 2x2 opening (erode then dilate) of the color
mask and the tail is the remainder. The shift offset is tail-length * sign,
where the sign comes from comparing the tail and body bounding boxes, and the
translation is applied with per-channel batched MatMuls against computed
permutation matrices relu(1 - (i - j - k)^2). Channels without a tail get
k = 0 (identity), so a single uniform graph handles both rectangles.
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
class TailSlideResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def _open2(m: np.ndarray) -> np.ndarray:
    H, W = m.shape
    e = np.zeros((H, W), int)
    e[: H - 1, : W - 1] = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    d = e.copy()
    d[1:, :] |= e[:-1, :]
    d[:, 1:] |= e[:, :-1]
    d[1:, 1:] |= e[:-1, :-1]
    return d


def predict(g: np.ndarray) -> np.ndarray | str:
    H, W = g.shape
    out = np.zeros((H, W), int)
    for c in range(1, 10):
        m = (g == c).astype(int)
        if m.sum() == 0:
            continue
        body = _open2(m)
        tail = m - body
        if (tail < 0).any():
            return "opening not a subset"
        length = tail.sum()
        if length == 0:
            out[body == 1] = c
            continue
        trs, tcs = np.where(tail == 1)
        brs, bcs = np.where(body == 1)
        if len(brs) == 0:
            return f"color {c} is all tail"
        up = trs.max() < brs.min()
        down = trs.min() > brs.max()
        left = tcs.max() < bcs.min()
        right = tcs.min() > bcs.max()
        if sum([up, down, left, right]) != 1:
            return f"ambiguous tail direction for color {c}"
        dr = -length if up else (length if down else 0)
        dc = -length if left else (length if right else 0)
        nrs, ncs = brs + dr, bcs + dc
        if nrs.min() < 0 or nrs.max() >= H or ncs.min() < 0 or ncs.max() >= W:
            return "shift leaves the grid"
        out[nrs, ncs] = c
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
            return "output is not a tail-slide-attach move"
    return None


def bbox_nodes(prefix: str, mask: str) -> list[onnx.NodeProto]:
    """Per-channel bbox extremes of a (1,10,30,30) mask -> (1,10,1,1) each."""
    nodes = []
    for axis, iota, tag in ((3, "iota_r", "r"), (2, "iota_c", "c")):
        nodes += [
            onnx.helper.make_node("ReduceSum", [mask], [f"{prefix}_{tag}prof_raw"], axes=[axis], keepdims=1),
            onnx.helper.make_node("Clip", [f"{prefix}_{tag}prof_raw"], [f"{prefix}_{tag}prof"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"{prefix}_{tag}prof", iota], [f"{prefix}_{tag}w"]),
            onnx.helper.make_node("ReduceMax", [f"{prefix}_{tag}w"], [f"{prefix}_{tag}1"], axes=[2, 3], keepdims=1),
            onnx.helper.make_node("Sub", ["one", f"{prefix}_{tag}prof"], [f"{prefix}_{tag}inv"]),
            onnx.helper.make_node("Mul", [f"{prefix}_{tag}inv", "big"], [f"{prefix}_{tag}big"]),
            onnx.helper.make_node("Add", [f"{prefix}_{tag}w", f"{prefix}_{tag}big"], [f"{prefix}_{tag}masked"]),
            onnx.helper.make_node("ReduceMin", [f"{prefix}_{tag}masked"], [f"{prefix}_{tag}0"], axes=[2, 3], keepdims=1),
        ]
    return nodes


def make_tail_slide_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    k2 = np.ones((CHANNELS, 1, 2, 2), dtype=np.float32)
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(k2, name="k2"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        # Per-channel 2x2 opening: body; remainder: tail.
        onnx.helper.make_node("Conv", ["marked", "k2"], ["er_raw"], group=CHANNELS,
                              kernel_shape=[2, 2], pads=[0, 0, 1, 1]),
        onnx.helper.make_node("Sub", ["er_raw", "three"], ["er_m3"]),
        onnx.helper.make_node("Clip", ["er_m3"], ["eroded"], min=0.0, max=1.0),
        onnx.helper.make_node("Conv", ["eroded", "k2"], ["di_raw"], group=CHANNELS,
                              kernel_shape=[2, 2], pads=[1, 1, 0, 0]),
        onnx.helper.make_node("Clip", ["di_raw"], ["body"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["marked", "body"], ["tail"]),
        onnx.helper.make_node("ReduceSum", ["tail"], ["tail_len"], axes=[2, 3], keepdims=1),
    ]
    nodes += bbox_nodes("t", "tail")
    nodes += bbox_nodes("b", "body")
    nodes += [
        # Direction flags from bbox comparisons (gated by tail_len = 0 anyway).
        onnx.helper.make_node("Sub", ["b_r0", "t_r1"], ["up_raw"]),
        onnx.helper.make_node("Clip", ["up_raw"], ["up_flag"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["t_r0", "b_r1"], ["down_raw"]),
        onnx.helper.make_node("Clip", ["down_raw"], ["down_flag"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["b_c0", "t_c1"], ["left_raw"]),
        onnx.helper.make_node("Clip", ["left_raw"], ["left_flag"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["t_c0", "b_c1"], ["right_raw"]),
        onnx.helper.make_node("Clip", ["right_raw"], ["right_flag"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["down_flag", "up_flag"], ["vsign"]),
        onnx.helper.make_node("Sub", ["right_flag", "left_flag"], ["hsign"]),
        onnx.helper.make_node("Mul", ["tail_len", "vsign"], ["dr"]),
        onnx.helper.make_node("Mul", ["tail_len", "hsign"], ["dc"]),
        # Row shift: Pr[c,i,j] = 1 iff j = i - dr_c -> moves body down by dr.
        onnx.helper.make_node("Sub", ["iota_r", "iota_c"], ["imj"]),
        onnx.helper.make_node("Sub", ["imj", "dr"], ["pr_off"]),
        onnx.helper.make_node("Mul", ["pr_off", "pr_off"], ["pr_sq"]),
        onnx.helper.make_node("Sub", ["one", "pr_sq"], ["pr_raw"]),
        onnx.helper.make_node("Relu", ["pr_raw"], ["p_rows"]),
        # Col shift: Pc[c,j,j'] = 1 iff j = j' - dc -> moves body right by dc.
        onnx.helper.make_node("Sub", ["iota_c", "iota_r"], ["jmi"]),
        onnx.helper.make_node("Sub", ["jmi", "dc"], ["pc_off"]),
        onnx.helper.make_node("Mul", ["pc_off", "pc_off"], ["pc_sq"]),
        onnx.helper.make_node("Sub", ["one", "pc_sq"], ["pc_raw"]),
        onnx.helper.make_node("Relu", ["pc_raw"], ["p_cols"]),
        onnx.helper.make_node("MatMul", ["p_rows", "body"], ["moved_v"]),
        onnx.helper.make_node("MatMul", ["moved_v", "p_cols"], ["moved"]),
        # Background channel inside the active grid.
        onnx.helper.make_node("ReduceSum", ["input"], ["present_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["present_raw"], ["present"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["moved"], ["fg_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["moved", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "tail_slide_attach", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> TailSlideResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = TailSlideResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_tail_slide_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return TailSlideResult(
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
    run_dir = args.work_dir / f"tail_slide_attach_{timestamp}"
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
