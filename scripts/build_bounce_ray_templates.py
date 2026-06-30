#!/usr/bin/env python3
"""Bounce-ray ONNX templates: a diagonal marker fires a ray that reflects off walls.

Rule family (task119-style): the input has a diagonal line of marker cells
(color 8), wall cells (color 2), and background. The ray continues the
diagonal from the marker head (the end whose next cell is free), painting
color 3. When the next cell is a wall the ray reflects (vertical surface
flips the column direction, horizontal surface flips the row direction,
corner flips both); leaving the active grid terminates the ray.

Implemented as a 4-direction photon automaton: one (1,1,30,30) state mask per
diagonal direction, advanced for ITERATIONS steps with shift convolutions.
Reflection probes are static tensors (shifted wall masks), so each iteration
is a handful of elementwise ops per direction.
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
DIAGS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
ITERATIONS = 14


@dataclass
class BounceRayResult:
    task: int
    status: str
    marker_color: int | None = None
    wall_color: int | None = None
    ray_color: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def simulate(grid: np.ndarray, marker_color: int, wall_color: int, ray_color: int) -> np.ndarray | None:
    H, W = grid.shape
    wall = grid == wall_color
    marker = grid == marker_color
    free = grid == 0

    def inb(r, c):
        return 0 <= r < H and 0 <= c < W

    heads = []
    for d in DIAGS:
        for r, c in np.argwhere(marker):
            if (inb(r - d[0], c - d[1]) and marker[r - d[0], c - d[1]]
                    and inb(r + d[0], c + d[1]) and free[r + d[0], c + d[1]]):
                heads.append(((r, c), d))
    if len(heads) != 1:
        return None
    (r, c), (dr, dc) = heads[0]
    pred = grid.copy()
    for _ in range(100):
        nr, nc = r + dr, c + dc
        if not inb(nr, nc):
            break
        if wall[nr, nc]:
            v = inb(r, c + dc) and wall[r, c + dc]
            h = inb(r + dr, c) and wall[r + dr, c]
            if v and not h:
                dc = -dc
            elif h and not v:
                dr = -dr
            else:
                dr, dc = -dr, -dc
            nr, nc = r + dr, c + dc
            if not inb(nr, nc) or wall[nr, nc] or marker[nr, nc]:
                return None
        if marker[nr, nc]:
            return None
        pred[nr, nc] = ray_color
        r, c = nr, nc
    return pred


def detect_rule(examples: list[dict]) -> tuple[int, int, int] | str:
    # Infer colors: marker = diagonal object color, wall, ray from outputs.
    marker_color, wall_color, ray_color = 8, 2, 3
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        in_colors = set(np.unique(i[i != 0]).tolist())
        if in_colors != {marker_color, wall_color}:
            return f"input colors {sorted(in_colors)} != [2, 8]"
        pred = simulate(i, marker_color, wall_color, ray_color)
        if pred is None:
            return "no unique marker head / ray got stuck"
        if not np.array_equal(pred, o):
            return "output is not a bouncing diagonal ray"
    return marker_color, wall_color, ray_color


def shift_kernel(dr: int, dc: int) -> np.ndarray:
    """Kernel that MOVES a mask by (dr, dc): out[x] = in[x - d]."""
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    kernel[0, 0, 1 - dr, 1 - dc] = 1.0
    return kernel


def read_kernel(dr: int, dc: int) -> np.ndarray:
    """Kernel that READS the (dr, dc) neighbor: out[x] = in[x + d]."""
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    kernel[0, 0, 1 + dr, 1 + dc] = 1.0
    return kernel


def dname(d: tuple[int, int]) -> str:
    return {(1, 1): "se", (1, -1): "sw", (-1, 1): "ne", (-1, -1): "nw"}[d]


def make_bounce_ray_model(marker_color: int, wall_color: int, ray_color: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    onehot_ray = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_ray[0, ray_color, 0, 0] = 1.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(np.asarray([marker_color], dtype=np.int64), name="marker_idx"),
        numpy_helper.from_array(np.asarray([wall_color], dtype=np.int64), name="wall_idx"),
        numpy_helper.from_array(onehot_ray, name="onehot_ray"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
    ]
    nodes = [
        onnx.helper.make_node("Gather", ["input", "marker_idx"], ["marker"], axis=1),
        onnx.helper.make_node("Gather", ["input", "wall_idx"], ["wall"], axis=1),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "marker"], ["present_nm"]),
        onnx.helper.make_node("Sub", ["present_nm", "wall"], ["free"]),
    ]
    # Static per-direction probe tensors.
    for d in DIAGS:
        n = dname(d)
        dr, dc = d
        initializers += [
            numpy_helper.from_array(shift_kernel(dr, dc), name=f"K_mv_{n}"),
            numpy_helper.from_array(read_kernel(dr, dc), name=f"K_rd_{n}"),
            numpy_helper.from_array(read_kernel(-dr, -dc), name=f"K_rdback_{n}"),
            numpy_helper.from_array(read_kernel(0, dc), name=f"K_rdh_{n}"),
            numpy_helper.from_array(read_kernel(dr, 0), name=f"K_rdv_{n}"),
        ]
        nodes += [
            onnx.helper.make_node("Conv", ["free", f"K_rd_{n}"], [f"freeahead_{n}"],
                                  kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Conv", ["wall", f"K_rd_{n}"], [f"wallahead_{n}"],
                                  kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Conv", ["wall", f"K_rdh_{n}"], [f"vsurf_{n}"],
                                  kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Conv", ["wall", f"K_rdv_{n}"], [f"hsurf_{n}"],
                                  kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            # Reflection routing masks (static): flip-dc only, flip-dr only, flip-both.
            onnx.helper.make_node("Mul", [f"vsurf_{n}", f"hsurf_{n}"], [f"vh_{n}"]),
            onnx.helper.make_node("Sub", [f"vsurf_{n}", f"vh_{n}"], [f"vonly_{n}"]),
            onnx.helper.make_node("Sub", [f"hsurf_{n}", f"vh_{n}"], [f"honly_{n}"]),
            onnx.helper.make_node("Add", [f"vsurf_{n}", f"hsurf_{n}"], [f"vorh_raw_{n}"]),
            onnx.helper.make_node("Sub", [f"vorh_raw_{n}", f"vh_{n}"], [f"vorh_{n}"]),
            onnx.helper.make_node("Sub", ["free", "free"], [f"zero_{n}"]),  # placeholder zero
            onnx.helper.make_node("Add", [f"vh_{n}", f"zero_{n}"], [f"both0_{n}"]),
            # flip-both applies when (v and h) or (neither): 1 - vorh + vh... compute below
            onnx.helper.make_node("Sub", ["present", "present"], [f"zz_{n}"]),
        ]
    # ones tensor for complement arithmetic
    initializers.append(numpy_helper.from_array(np.ones((1, 1, HEIGHT, WIDTH), dtype=np.float32), name="ones_grid"))
    for d in DIAGS:
        n = dname(d)
        nodes += [
            onnx.helper.make_node("Sub", ["ones_grid", f"vorh_{n}"], [f"neither_{n}"]),
            onnx.helper.make_node("Add", [f"vh_{n}", f"neither_{n}"], [f"flipboth_{n}"]),
            # Marker head detection for this direction.
            onnx.helper.make_node("Conv", ["marker", f"K_rdback_{n}"], [f"mback_{n}"],
                                  kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Mul", ["marker", f"mback_{n}"], [f"mpair_{n}"]),
            onnx.helper.make_node("Mul", [f"mpair_{n}", f"freeahead_{n}"], [f"head_{n}"]),
            # Initial photon: first free cell beyond the head.
            onnx.helper.make_node("Conv", [f"head_{n}", f"K_mv_{n}"], [f"s_{n}_0"],
                                  kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        ]
    # paint starts as union of initial photons
    nodes += [
        onnx.helper.make_node("Add", ["s_se_0", "s_sw_0"], ["paint_a0"]),
        onnx.helper.make_node("Add", ["s_ne_0", "s_nw_0"], ["paint_b0"]),
        onnx.helper.make_node("Add", ["paint_a0", "paint_b0"], ["paint_0"]),
    ]

    def flip_dc(d):
        return (d[0], -d[1])

    def flip_dr(d):
        return (-d[0], d[1])

    def flip_both(d):
        return (-d[0], -d[1])

    for k in range(1, ITERATIONS + 1):
        # Compute movement and reflections for every direction.
        for d in DIAGS:
            n = dname(d)
            prev = f"s_{n}_{k-1}"
            nodes += [
                onnx.helper.make_node("Mul", [prev, f"freeahead_{n}"], [f"go_{n}_{k}"]),
                onnx.helper.make_node("Conv", [f"go_{n}_{k}", f"K_mv_{n}"], [f"mv_{n}_{k}"],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
                onnx.helper.make_node("Mul", [prev, f"wallahead_{n}"], [f"hit_{n}_{k}"]),
                onnx.helper.make_node("Mul", [f"hit_{n}_{k}", f"vonly_{n}"], [f"r_dc_{n}_{k}"]),
                onnx.helper.make_node("Mul", [f"hit_{n}_{k}", f"honly_{n}"], [f"r_dr_{n}_{k}"]),
                onnx.helper.make_node("Mul", [f"hit_{n}_{k}", f"flipboth_{n}"], [f"r_bb_{n}_{k}"]),
            ]
        for d in DIAGS:
            n = dname(d)
            src_dc = dname(flip_dc(d))   # photons that were moving flip_dc(d) and flip dc -> d
            src_dr = dname(flip_dr(d))
            src_bb = dname(flip_both(d))
            nodes += [
                onnx.helper.make_node("Add", [f"mv_{n}_{k}", f"r_dc_{src_dc}_{k}"], [f"sa_{n}_{k}"]),
                onnx.helper.make_node("Add", [f"sa_{n}_{k}", f"r_dr_{src_dr}_{k}"], [f"sb_{n}_{k}"]),
                onnx.helper.make_node("Add", [f"sb_{n}_{k}", f"r_bb_{src_bb}_{k}"], [f"s_{n}_{k}"]),
            ]
        nodes += [
            onnx.helper.make_node("Add", [f"mv_se_{k}", f"mv_sw_{k}"], [f"pa_{k}"]),
            onnx.helper.make_node("Add", [f"mv_ne_{k}", f"mv_nw_{k}"], [f"pb_{k}"]),
            onnx.helper.make_node("Add", [f"pa_{k}", f"pb_{k}"], [f"pc_{k}"]),
            onnx.helper.make_node("Add", [f"paint_{k-1}", f"pc_{k}"], [f"praw_{k}"]),
            onnx.helper.make_node("Clip", [f"praw_{k}"], [f"paint_{k}"], min=0.0, max=1.0),
        ]
    final_paint = f"paint_{ITERATIONS}"
    nodes += [
        # Ray cells are free by construction; recolor them.
        onnx.helper.make_node("Mul", [final_paint, "free"], ["ray"]),
        onnx.helper.make_node("Mul", ["ray", "onehot_ray"], ["ray_chan"]),
        onnx.helper.make_node("Mul", ["ray", "onehot_bg"], ["ray_bg"]),
        onnx.helper.make_node("Add", ["input", "ray_chan"], ["with_ray"]),
        onnx.helper.make_node("Sub", ["with_ray", "ray_bg"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "bounce_ray", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> BounceRayResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = BounceRayResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_rule(examples)
    if isinstance(detected, str):
        result.reason = detected
        return result
    marker_color, wall_color, ray_color = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_bounce_ray_model(marker_color, wall_color, ray_color), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return BounceRayResult(
        task=task_num,
        status="solved",
        marker_color=marker_color,
        wall_color=wall_color,
        ray_color=ray_color,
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
    run_dir = args.work_dir / f"bounce_ray_{timestamp}"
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
