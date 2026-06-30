#!/usr/bin/env python3
"""Unified flood / enclosure ONNX templates (workflow cluster c1).

Two generalizing variants, both computed dynamically in-graph via a synchronous
4-connected flood seeded at the active-grid border:

- variant "fill_erase" (task 338): every wall (non-background) cell is erased to
  background, and every background (color-0) cell that the border flood cannot
  reach (i.e. enclosed by walls) is recolored to a fixed fill color F. Output is
  zero everywhere except the enclosed interiors.

- variant "enclose_recolor" (task 279): a shape is a 4-connected component of a
  single color S. A shape that encloses a hole (a non-S region the border flood
  cannot reach) is recolored entirely to F; shapes that enclose nothing are left
  unchanged. Implemented as a second flood through the S-mask seeded at the
  S-cells adjacent to an enclosed hole, so the whole enclosing component flips.

The flood is N synchronous rounds of a 3x3 cross+center Conv min-masked by the
free mask; N is chosen comfortably above the largest grid dimension.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import deque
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
ITERATIONS = 32
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class Result:
    task: int
    status: str
    variant: str | None = None
    shape_color: int | None = None
    fill_color: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


# ---------------------------------------------------------------------------
# numpy reference rules (for detection)
# ---------------------------------------------------------------------------

def border_reach(free: np.ndarray) -> np.ndarray:
    H, W = free.shape
    reach = np.zeros_like(free, dtype=bool)
    q = deque()
    for r in range(H):
        for c in range(W):
            if (r == 0 or c == 0 or r == H - 1 or c == W - 1) and free[r, c]:
                reach[r, c] = True
                q.append((r, c))
    while q:
        a, b = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            na, nb = a + dr, b + dc
            if 0 <= na < H and 0 <= nb < W and free[na, nb] and not reach[na, nb]:
                reach[na, nb] = True
                q.append((na, nb))
    return reach


def comps(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for r in range(H):
        for c in range(W):
            if mask[r, c] and not seen[r, c]:
                q = deque([(r, c)])
                seen[r, c] = True
                cur = []
                while q:
                    a, b = q.popleft()
                    cur.append((a, b))
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        na, nb = a + dr, b + dc
                        if 0 <= na < H and 0 <= nb < W and mask[na, nb] and not seen[na, nb]:
                            seen[na, nb] = True
                            q.append((na, nb))
                out.append(cur)
    return out


def predict_fill_erase(grid: np.ndarray, fill: int) -> np.ndarray:
    free = grid == 0
    reach = border_reach(free)
    enc = free & ~reach
    out = np.zeros_like(grid)
    out[enc] = fill
    return out


def predict_enclose_recolor(grid: np.ndarray, S: int, F: int) -> np.ndarray:
    H, W = grid.shape
    free = grid != S
    reach = border_reach(free)
    hole = free & ~reach
    out = grid.copy()
    for comp in comps(grid == S):
        encloses = False
        for (a, b) in comp:
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                na, nb = a + dr, b + dc
                if 0 <= na < H and 0 <= nb < W and hole[na, nb]:
                    encloses = True
        if encloses:
            for (a, b) in comp:
                out[a, b] = F
    return out


def detect_rule(examples: list[dict]) -> tuple | None:
    if any(np.array(e["input"]).shape != np.array(e["output"]).shape for e in examples):
        return None
    new_colors: set[int] = set()
    icolors: set[int] = set()
    for e in examples:
        i = np.array(e["input"])
        o = np.array(e["output"])
        new_colors |= set(int(v) for v in o[i != o])
        icolors |= set(int(v) for v in i.ravel())
    if not new_colors:
        return None
    nontrivial = any((np.array(e["input"]) != np.array(e["output"])).any() for e in examples)
    if not nontrivial:
        return None
    # variant fill_erase
    for F in sorted(new_colors):
        if all(np.array_equal(predict_fill_erase(np.array(e["input"]), F), np.array(e["output"])) for e in examples):
            return ("fill_erase", None, F)
    # variant enclose_recolor
    for S in sorted(icolors):
        for F in sorted(new_colors):
            if F == S:
                continue
            if all(
                np.array_equal(predict_enclose_recolor(np.array(e["input"]), S, F), np.array(e["output"]))
                for e in examples
            ):
                return ("enclose_recolor", S, F)
    return None


# ---------------------------------------------------------------------------
# ONNX builders
# ---------------------------------------------------------------------------

def _flood_kernel() -> np.ndarray:
    k = np.zeros((1, 1, 3, 3), dtype=np.float32)
    k[0, 0, 0, 1] = k[0, 0, 1, 0] = k[0, 0, 1, 2] = k[0, 0, 2, 1] = k[0, 0, 1, 1] = 1.0
    return k


def _cross_kernel() -> np.ndarray:
    k = np.zeros((1, 1, 3, 3), dtype=np.float32)
    k[0, 0, 0, 1] = k[0, 0, 1, 0] = k[0, 0, 1, 2] = k[0, 0, 2, 1] = 1.0
    return k


def make_fill_erase_model(fill: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    empty_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    empty_sel[0, 0, 0, 0] = 1.0
    # present -> channel 0 (every active cell starts as background color 0).
    bg_w = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    bg_w[0, 0, 0, 0] = 1.0
    # enclosed -> move channel 0 to channel F.
    delta_w = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    delta_w[0, 0, 0, 0] = -1.0
    delta_w[fill, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(empty_sel, name="W_empty"),
        numpy_helper.from_array(_cross_kernel(), name="W_cross"),
        numpy_helper.from_array(_flood_kernel(), name="W_flood"),
        numpy_helper.from_array(bg_w, name="W_bg"),
        numpy_helper.from_array(delta_w, name="W_delta"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
    ]
    nodes = [
        # empty = color-0 channel; present = any channel (distinguishes padding).
        onnx.helper.make_node("Conv", ["input", "W_empty"], ["empty_raw"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # active empty cell = empty channel AND present.
        onnx.helper.make_node("Mul", ["empty_raw", "present"], ["empty"]),
        # border seed: active empty cells with fewer than 4 present neighbours.
        onnx.helper.make_node("Conv", ["present", "W_cross"], ["nbr"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Sub", ["four", "nbr"], ["bnd_raw"]),
        onnx.helper.make_node("Relu", ["bnd_raw"], ["bnd"]),
        onnx.helper.make_node("Mul", ["empty", "bnd"], ["seed_raw"]),
        onnx.helper.make_node("Min", ["empty", "seed_raw"], ["flood_0"]),
    ]
    prev = "flood_0"
    for idx in range(1, ITERATIONS + 1):
        nodes += [
            onnx.helper.make_node("Conv", [prev, "W_flood"], [f"fr_{idx}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Min", ["empty", f"fr_{idx}"], [f"flood_{idx}"]),
        ]
        prev = f"flood_{idx}"
    nodes += [
        # enclosed = empty AND not reached.
        onnx.helper.make_node("Sub", ["empty", prev], ["enc"]),
        # background one-hot for every active cell, then move enclosed cells to F.
        onnx.helper.make_node("Conv", ["present", "W_bg"], ["bg"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Conv", ["enc", "W_delta"], ["delta"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Add", ["bg", "delta"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "fill_erase", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def make_enclose_recolor_model(S: int, F: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    shape_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    shape_sel[0, S, 0, 0] = 1.0
    # delta moves a flagged S-cell from channel S to channel F.
    delta_w = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    delta_w[S, 0, 0, 0] = -1.0
    delta_w[F, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(shape_sel, name="W_shape"),
        numpy_helper.from_array(_cross_kernel(), name="W_cross"),
        numpy_helper.from_array(_flood_kernel(), name="W_flood"),
        numpy_helper.from_array(delta_w, name="W_delta"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_shape"], ["shape"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # free = present AND not shape (active non-S cells).
        onnx.helper.make_node("Sub", ["present", "shape"], ["free"]),
        # border seed for the FREE flood: free cells with fewer than 4 present neighbours.
        onnx.helper.make_node("Conv", ["present", "W_cross"], ["nbr"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Sub", ["four", "nbr"], ["bnd_raw"]),
        onnx.helper.make_node("Relu", ["bnd_raw"], ["bnd"]),
        onnx.helper.make_node("Mul", ["free", "bnd"], ["fseed_raw"]),
        onnx.helper.make_node("Min", ["free", "fseed_raw"], ["ff_0"]),
    ]
    prev = "ff_0"
    for idx in range(1, ITERATIONS + 1):
        nodes += [
            onnx.helper.make_node("Conv", [prev, "W_flood"], [f"ffr_{idx}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Min", ["free", f"ffr_{idx}"], [f"ff_{idx}"]),
        ]
        prev = f"ff_{idx}"
    nodes += [
        # hole = free AND not reached.
        onnx.helper.make_node("Sub", ["free", prev], ["hole"]),
        # S-cells adjacent to a hole cell seed the shape flood.
        onnx.helper.make_node("Conv", ["hole", "W_cross"], ["hole_nbr"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Mul", ["shape", "hole_nbr"], ["sseed_raw"]),
        onnx.helper.make_node("Clip", ["sseed_raw"], ["sseed"], min=0.0, max=1.0),
        onnx.helper.make_node("Min", ["shape", "sseed"], ["sf_0"]),
    ]
    prev = "sf_0"
    for idx in range(1, ITERATIONS + 1):
        nodes += [
            onnx.helper.make_node("Conv", [prev, "W_flood"], [f"sfr_{idx}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Min", ["shape", f"sfr_{idx}"], [f"sf_{idx}"]),
        ]
        prev = f"sf_{idx}"
    nodes += [
        # flagged S-cells (whole enclosing components) recolored S -> F.
        onnx.helper.make_node("Conv", [prev, "W_delta"], ["delta"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Add", ["input", "delta"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "enclose_recolor", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


# ---------------------------------------------------------------------------
# verification + driver
# ---------------------------------------------------------------------------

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
    detected = detect_rule(examples)
    if detected is None:
        result.reason = "no flood/enclosure variant matches"
        return result
    variant, S, F = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    if variant == "fill_erase":
        onnx.save(make_fill_erase_model(F), model_path)
    else:
        onnx.save(make_enclose_recolor_model(S, F), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.variant = variant
        result.reason = str(exc)
        return result
    return Result(
        task=task_num,
        status="solved",
        variant=variant,
        shape_color=S,
        fill_color=F,
        examples=len(examples),
        memory=memory,
        params=params,
        estimated_points=points,
        model_path=str(model_path),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "wf_flood_enclose_c1")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    model_dir = args.out_dir / "models"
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
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved variant={result.variant} "
                f"S={result.shape_color} F={result.fill_color} mem={result.memory} params={result.params} "
                f"est_points={result.estimated_points:.3f}",
                flush=True,
            )
        elif result.status == "failed":
            print(f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} FAILED: {result.reason}", flush=True)

    metrics_path = args.out_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    solved = [r for r in results if r.status == "solved"]
    summary = {
        "out_dir": str(args.out_dir),
        "model_dir": str(model_dir),
        "metrics_path": str(metrics_path),
        "tasks_solved": len(solved),
        "estimated_points": sum(r.estimated_points or 0.0 for r in solved),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
