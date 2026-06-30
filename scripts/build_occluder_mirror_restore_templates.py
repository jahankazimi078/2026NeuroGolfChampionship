#!/usr/bin/env python3
"""Occluder-mirror-restore ONNX templates: remove a solid rectangle, mirror-repair.

Rule family (task071): a solid rectangle of one color partially covers a shape
of another color that is symmetric about a vertical axis. The output deletes
the rectangle and restores the hidden shape cells by mirroring across the
shape's symmetry axis. The occluder channel is detected by projection
arithmetic (cell count == bounding-box area); the axis sum s = cmin + cmax of
the shape in any row outside the occluder's row range (all such rows agree).
The mirror is a dynamic MatMul with Q[c, c'] = relu(1 - (c + c' - s)^2), and
the restored shape is the plain union shape | mirror(shape).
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


@dataclass
class OccluderMirrorRestoreResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    colors = sorted(set(grid.ravel()) - {0})
    if len(colors) != 2:
        return None
    solid = []
    for color in colors:
        rs, cs = np.where(grid == color)
        area = (rs.max() - rs.min() + 1) * (cs.max() - cs.min() + 1)
        if len(rs) == area:
            solid.append(color)
    if len(solid) != 1:
        return None
    occ = solid[0]
    shp = colors[0] if colors[1] == occ else colors[1]
    occ_rows = np.where((grid == occ).any(axis=1))[0]
    r0, r1 = occ_rows.min(), occ_rows.max()
    shp_mask = grid == shp
    s_vals = set()
    for r in range(grid.shape[0]):
        if r0 <= r <= r1:
            continue
        cs = np.where(shp_mask[r])[0]
        if len(cs):
            s_vals.add(int(cs.min() + cs.max()))
    if len(s_vals) != 1:
        return None
    s = s_vals.pop()
    rs, cs = np.where(shp_mask)
    mc = s - cs
    if not ((mc >= 0) & (mc < grid.shape[1])).all():
        return None
    mirror = np.zeros_like(shp_mask)
    mirror[rs, mc] = True
    return np.where(shp_mask | mirror, shp, 0)


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not a unique-solid-occluder over a mirror-symmetric shape"
        if not np.array_equal(pred, o):
            return "output is not the occluder-deleted mirror restoration"
    return None


def make_occluder_mirror_restore_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    bg_weight = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    bg_weight[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(bg_weight, name="bg_weight"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG_POS, dtype=np.float32), name="big_pos"),
    ]
    nodes = [
        # Per-channel cell counts and bounding-box extents.
        onnx.helper.make_node("ReduceSum", ["input"], ["cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["cnt"], ["has_raw"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["has_raw", "chan_mask"], ["has"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["rowp_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["rowp_raw"], ["rowhas"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["rowhas", "iota_r"], ["rpos"]),
        onnx.helper.make_node("ReduceMax", ["rpos"], ["rmax"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "rowhas"], ["rinv"]),
        onnx.helper.make_node("Mul", ["rinv", "big_pos"], ["rpen"]),
        onnx.helper.make_node("Add", ["rpos", "rpen"], ["rmasked"]),
        onnx.helper.make_node("ReduceMin", ["rmasked"], ["rmin"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["input"], ["colp_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["colp_raw"], ["colhas"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["colhas", "iota_c"], ["cpos"]),
        onnx.helper.make_node("ReduceMax", ["cpos"], ["cmaxch"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "colhas"], ["cinv"]),
        onnx.helper.make_node("Mul", ["cinv", "big_pos"], ["cpen"]),
        onnx.helper.make_node("Add", ["cpos", "cpen"], ["cmasked"]),
        onnx.helper.make_node("ReduceMin", ["cmasked"], ["cminch"], axes=[3], keepdims=1),
        # Occluder one-hot: channel whose count fills its bounding box exactly.
        onnx.helper.make_node("Sub", ["rmax", "rmin"], ["exr_m1"]),
        onnx.helper.make_node("Add", ["exr_m1", "one"], ["exr"]),
        onnx.helper.make_node("Sub", ["cmaxch", "cminch"], ["exc_m1"]),
        onnx.helper.make_node("Add", ["exc_m1", "one"], ["exc"]),
        onnx.helper.make_node("Mul", ["exr", "exc"], ["area"]),
        onnx.helper.make_node("Sub", ["area", "cnt"], ["slack"]),
        onnx.helper.make_node("Clip", ["slack"], ["slack_cl"], min=0.0, max=2.0),
        onnx.helper.make_node("Mul", ["slack_cl", "slack_cl"], ["slack_sq"]),
        onnx.helper.make_node("Sub", ["one", "slack_sq"], ["solid_raw"]),
        onnx.helper.make_node("Relu", ["solid_raw"], ["solid_all"]),
        onnx.helper.make_node("Mul", ["solid_all", "chan_mask"], ["is_solid"]),
        onnx.helper.make_node("Sub", ["one", "is_solid"], ["not_solid"]),
        onnx.helper.make_node("Mul", ["has", "not_solid"], ["shape_sel"]),
        # The shape grid (1x1 Conv with the dynamic channel selector as weight)
        # and the clean-row gate (rows outside the occluder span).
        onnx.helper.make_node("Conv", ["input", "shape_sel"], ["shape"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Mul", ["rowhas", "is_solid"], ["occ_rows_ch"]),
        onnx.helper.make_node("ReduceSum", ["occ_rows_ch"], ["occ_rowmask"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["rowhas", "shape_sel"], ["shp_rows_ch"]),
        onnx.helper.make_node("ReduceSum", ["shp_rows_ch"], ["shp_rowmask"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "occ_rowmask"], ["occ_rowinv"]),
        onnx.helper.make_node("Mul", ["shp_rowmask", "occ_rowinv"], ["clean"]),
        # Axis sum s = cmin_r + cmax_r over any clean row (they all agree).
        onnx.helper.make_node("Mul", ["shape", "iota_c"], ["cpos_g"]),
        onnx.helper.make_node("ReduceMax", ["cpos_g"], ["cmax_r"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "shape"], ["sh_inv"]),
        onnx.helper.make_node("Mul", ["sh_inv", "big_pos"], ["sh_pen"]),
        onnx.helper.make_node("Add", ["cpos_g", "sh_pen"], ["cpos_m"]),
        onnx.helper.make_node("ReduceMin", ["cpos_m"], ["cmin_r"], axes=[3], keepdims=1),
        onnx.helper.make_node("Add", ["cmin_r", "cmax_r"], ["s_row"]),
        onnx.helper.make_node("Mul", ["s_row", "clean"], ["s_gated"]),
        onnx.helper.make_node("ReduceMax", ["s_gated"], ["s"], keepdims=1),
        # Mirror matrix Q[c, c'] = 1 iff c + c' = s; restored = shape | shape @ Q.
        onnx.helper.make_node("Add", ["iota_r", "iota_c"], ["idx_sum"]),
        onnx.helper.make_node("Sub", ["idx_sum", "s"], ["q_off"]),
        onnx.helper.make_node("Mul", ["q_off", "q_off"], ["q_sq"]),
        onnx.helper.make_node("Sub", ["one", "q_sq"], ["q_raw"]),
        onnx.helper.make_node("Relu", ["q_raw"], ["q_mat"]),
        onnx.helper.make_node("MatMul", ["shape", "q_mat"], ["mirrored"]),
        onnx.helper.make_node("Add", ["shape", "mirrored"], ["union_raw"]),
        onnx.helper.make_node("Clip", ["union_raw"], ["restored"], min=0.0, max=1.0),
        # One-hot output: shape color where restored, background elsewhere
        # in-grid, all-zero outside. Assembled by a 1x1 Conv mapping the
        # 2-channel (bg, restored) stack through (bg_weight | shape_sel).
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["restored", "present"], ["restored_in"]),
        onnx.helper.make_node("Sub", ["present", "restored_in"], ["bg_grid"]),
        onnx.helper.make_node("Concat", ["bg_grid", "restored_in"], ["stack"], axis=1),
        onnx.helper.make_node("Transpose", ["shape_sel"], ["shape_sel_t"], perm=[1, 0, 2, 3]),
        onnx.helper.make_node("Concat", ["bg_weight", "shape_sel_t"], ["out_weight"], axis=1),
        onnx.helper.make_node("Conv", ["stack", "out_weight"], ["output"], kernel_shape=[1, 1]),
    ]
    graph = onnx.helper.make_graph(nodes, "occluder_mirror_restore", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> OccluderMirrorRestoreResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = OccluderMirrorRestoreResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_occluder_mirror_restore_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return OccluderMirrorRestoreResult(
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
    run_dir = args.work_dir / f"occluder_mirror_restore_{timestamp}"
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
