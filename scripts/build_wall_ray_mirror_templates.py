#!/usr/bin/env python3
"""Wall-ray-mirror ONNX templates.

Rule family (task148): two parallel walls of 2s (vertical line segments; a
transpose blend handles a hypothetical horizontal variant). 8-dots are
row-aligned with one wall (wall1): each dot becomes 4 and the gap between the
dot and wall1's column fills with 8. The other wall (wall2) receives, at the
same row offsets from its own top, full rows of 8 across the grid (skipping
wall2's column).

Wall columns come from column-count projections; wall1 is the wall whose row
span contains all the dots. The mirrored ray rows are the dot-row indicator
shifted by (wall2_top - wall1_top) via a computed permutation MatMul, and the
dot-to-wall gaps use strict cumulative dot masks against side-selected column
step masks.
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
class WallRayResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(g: np.ndarray) -> np.ndarray | str:
    if not set(np.unique(g)) <= {0, 2, 8}:
        return "colors beyond {0,2,8}"
    w2 = g == 2
    colc, rowc = w2.sum(axis=0), w2.sum(axis=1)
    if colc.max() == rowc.max():
        return "wall orientation ambiguous"
    transposed = colc.max() < rowc.max()
    if transposed:
        g = g.T
        w2 = g == 2
        colc = w2.sum(axis=0)
    H, W = g.shape
    d8 = g == 8
    wallcols = np.where(colc > 0)[0]
    if len(wallcols) != 2:
        return f"expected 2 wall columns, got {len(wallcols)}"
    spans = {}
    for cc in wallcols:
        rr = np.where(w2[:, cc])[0]
        if not np.all(np.diff(rr) == 1):
            return "wall not contiguous"
        spans[cc] = (rr.min(), rr.max())
    drs, dcs = np.where(d8)
    if len(drs) == 0:
        return "no dots"
    if len(set(drs.tolist())) != len(drs):
        return "two dots share a row"
    ins = {cc: bool(((drs >= spans[cc][0]) & (drs <= spans[cc][1])).all()) for cc in wallcols}
    if sum(ins.values()) != 1:
        return "dot span does not pick a unique wall"
    c1 = wallcols[0] if ins[wallcols[0]] else wallcols[1]
    c2 = wallcols[1] if c1 == wallcols[0] else wallcols[0]
    t1, t2 = spans[c1][0], spans[c2][0]
    out = g.copy()
    for r, c in zip(drs, dcs):
        out[r, c] = 4
        lo, hi = (c + 1, c1) if c < c1 else (c1 + 1, c)
        for j in range(lo, hi):
            if out[r, j] != 0:
                return f"gap conflict at ({r},{j})"
            out[r, j] = 8
        r2 = t2 + (r - t1)
        if r2 < 0 or r2 >= H:
            return "mirrored ray row outside grid"
        for j in range(W):
            if j == c2:
                continue
            if out[r2, j] != 0:
                return f"ray conflict at ({r2},{j})"
            out[r2, j] = 8
    return out.T if transposed else out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if isinstance(pred, str):
            return pred
        if not np.array_equal(pred, o):
            return "output is not a wall-ray mirror"
    return None


def make_wall_ray_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    def onehot_ch(c: int) -> np.ndarray:
        v = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
        v[0, c, 0, 0] = 1.0
        return v

    # SU[j', j] = 1 iff j' < j: row-cum of dots strictly to the left.
    strict_upper = np.triu(np.ones((WIDTH, WIDTH), dtype=np.float32), k=1)
    initializers = [
        numpy_helper.from_array(onehot_ch(0), name="onehot_bg"),
        numpy_helper.from_array(onehot_ch(2), name="onehot_2"),
        numpy_helper.from_array(onehot_ch(4), name="onehot_4"),
        numpy_helper.from_array(onehot_ch(8), name="onehot_8"),
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="idx0"),
        numpy_helper.from_array(np.asarray([2], dtype=np.int64), name="idx2"),
        numpy_helper.from_array(np.asarray([8], dtype=np.int64), name="idx8"),
        numpy_helper.from_array(strict_upper, name="strict_upper"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]
    nodes = [
        # Orientation: walls vertical iff max column count of 2s > max row count.
        onnx.helper.make_node("Gather", ["input", "idx2"], ["w2_orig"], axis=1),
        onnx.helper.make_node("ReduceSum", ["w2_orig", ], ["cc_o"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["cc_o"], ["cc_max"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["w2_orig"], ["rc_o"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["rc_o"], ["rc_max"], keepdims=1),
        onnx.helper.make_node("Sub", ["cc_max", "rc_max"], ["fv_raw"]),
        onnx.helper.make_node("Clip", ["fv_raw"], ["f_vert"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "f_vert"], ["f_horz"]),
        onnx.helper.make_node("Transpose", ["input"], ["input_t"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("Mul", ["input", "f_vert"], ["in_v"]),
        onnx.helper.make_node("Mul", ["input_t", "f_horz"], ["in_h"]),
        onnx.helper.make_node("Add", ["in_v", "in_h"], ["x"]),
        # Working-frame masks.
        onnx.helper.make_node("Gather", ["x", "idx2"], ["w2"], axis=1),
        onnx.helper.make_node("Gather", ["x", "idx8"], ["d8"], axis=1),
        onnx.helper.make_node("Gather", ["x", "idx0"], ["x0"], axis=1),
        onnx.helper.make_node("ReduceSum", ["x"], ["present_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["present_raw"], ["present"], min=0.0, max=1.0),
        # The two wall columns: extreme flagged column indices.
        onnx.helper.make_node("ReduceSum", ["w2"], ["colcnt"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["colcnt"], ["colflag"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["colflag", "iota_c"], ["colpos"]),
        onnx.helper.make_node("ReduceMax", ["colpos"], ["c_b"], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "colflag"], ["colinv"]),
        onnx.helper.make_node("Mul", ["colinv", "big"], ["colpen"]),
        onnx.helper.make_node("Add", ["colpos", "colpen"], ["colmasked"]),
        onnx.helper.make_node("ReduceMin", ["colmasked"], ["c_a"], keepdims=1),
    ]
    # Per-wall masks and row spans.
    for tag, cvar in (("a", "c_a"), ("b", "c_b")):
        nodes += [
            onnx.helper.make_node("Sub", ["iota_c", cvar], [f"cd_{tag}"]),
            onnx.helper.make_node("Mul", [f"cd_{tag}", f"cd_{tag}"], [f"cdsq_{tag}"]),
            onnx.helper.make_node("Sub", ["one", f"cdsq_{tag}"], [f"con_{tag}_raw"]),
            onnx.helper.make_node("Relu", [f"con_{tag}_raw"], [f"colone_{tag}"]),
            onnx.helper.make_node("Mul", ["w2", f"colone_{tag}"], [f"wall_{tag}"]),
            onnx.helper.make_node("ReduceSum", [f"wall_{tag}"], [f"wr_{tag}_raw"], axes=[3], keepdims=1),
            onnx.helper.make_node("Clip", [f"wr_{tag}_raw"], [f"wrow_{tag}"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"wrow_{tag}", "iota_r"], [f"wpos_{tag}"]),
            onnx.helper.make_node("ReduceMax", [f"wpos_{tag}"], [f"bot_{tag}"], keepdims=1),
            onnx.helper.make_node("Sub", ["one", f"wrow_{tag}"], [f"winv_{tag}"]),
            onnx.helper.make_node("Mul", [f"winv_{tag}", "big"], [f"wpen_{tag}"]),
            onnx.helper.make_node("Add", [f"wpos_{tag}", f"wpen_{tag}"], [f"wmask_{tag}"]),
            onnx.helper.make_node("ReduceMin", [f"wmask_{tag}"], [f"top_{tag}"], keepdims=1),
            # Row-span mask [top..bot].
            onnx.helper.make_node("Sub", ["iota_r", f"top_{tag}"], [f"ge_{tag}_raw"]),
            onnx.helper.make_node("Add", [f"ge_{tag}_raw", "one"], [f"ge_{tag}_m"]),
            onnx.helper.make_node("Clip", [f"ge_{tag}_m"], [f"ge_{tag}"], min=0.0, max=1.0),
            onnx.helper.make_node("Sub", [f"bot_{tag}", "iota_r"], [f"le_{tag}_raw"]),
            onnx.helper.make_node("Add", [f"le_{tag}_raw", "one"], [f"le_{tag}_m"]),
            onnx.helper.make_node("Clip", [f"le_{tag}_m"], [f"le_{tag}"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"ge_{tag}", f"le_{tag}"], [f"span_{tag}"]),
        ]
    nodes += [
        # wall1 = the wall whose span holds all dots.
        onnx.helper.make_node("ReduceSum", ["d8"], ["cnt8"], keepdims=1),
        onnx.helper.make_node("Mul", ["d8", "span_a"], ["d_in_a"]),
        onnx.helper.make_node("ReduceSum", ["d_in_a"], ["cnt_in_a"], keepdims=1),
        onnx.helper.make_node("Sub", ["cnt_in_a", "cnt8"], ["ia_d"]),
        onnx.helper.make_node("Mul", ["ia_d", "ia_d"], ["ia_sq"]),
        onnx.helper.make_node("Sub", ["one", "ia_sq"], ["ia_raw"]),
        onnx.helper.make_node("Relu", ["ia_raw"], ["in_a"]),
        onnx.helper.make_node("Sub", ["one", "in_a"], ["in_b"]),
        # wall1/wall2 parameters by blending.
        onnx.helper.make_node("Mul", ["c_a", "in_a"], ["c1_a"]),
        onnx.helper.make_node("Mul", ["c_b", "in_b"], ["c1_b"]),
        onnx.helper.make_node("Add", ["c1_a", "c1_b"], ["c1"]),
        onnx.helper.make_node("Mul", ["c_b", "in_a"], ["c2_a"]),
        onnx.helper.make_node("Mul", ["c_a", "in_b"], ["c2_b"]),
        onnx.helper.make_node("Add", ["c2_a", "c2_b"], ["c2"]),
        onnx.helper.make_node("Mul", ["top_a", "in_a"], ["t1_a"]),
        onnx.helper.make_node("Mul", ["top_b", "in_b"], ["t1_b"]),
        onnx.helper.make_node("Add", ["t1_a", "t1_b"], ["t1"]),
        onnx.helper.make_node("Mul", ["top_b", "in_a"], ["t2_a"]),
        onnx.helper.make_node("Mul", ["top_a", "in_b"], ["t2_b"]),
        onnx.helper.make_node("Add", ["t2_a", "t2_b"], ["t2"]),
        # Gap fill between each dot and wall1 (side-selected strict cums).
        onnx.helper.make_node("MatMul", ["d8", "strict_upper"], ["right_raw"]),
        onnx.helper.make_node("Clip", ["right_raw"], ["right_of_dot"], min=0.0, max=1.0),
        onnx.helper.make_node("Transpose", ["strict_upper"], ["strict_lower"], perm=[1, 0]),
        onnx.helper.make_node("MatMul", ["d8", "strict_lower"], ["left_raw"]),
        onnx.helper.make_node("Clip", ["left_raw"], ["left_of_dot"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["c1", "iota_c"], ["jlt_raw"]),
        onnx.helper.make_node("Clip", ["jlt_raw"], ["j_lt_c1"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["iota_c", "c1"], ["jgt_raw"]),
        onnx.helper.make_node("Clip", ["jgt_raw"], ["j_gt_c1"], min=0.0, max=1.0),
        # Side: all dots left of wall1?
        onnx.helper.make_node("Mul", ["d8", "j_lt_c1"], ["d_left"]),
        onnx.helper.make_node("ReduceSum", ["d_left"], ["cnt_left"], keepdims=1),
        onnx.helper.make_node("Sub", ["cnt_left", "cnt8"], ["sl_d"]),
        onnx.helper.make_node("Mul", ["sl_d", "sl_d"], ["sl_sq"]),
        onnx.helper.make_node("Sub", ["one", "sl_sq"], ["sl_raw"]),
        onnx.helper.make_node("Relu", ["sl_raw"], ["side_right"]),
        onnx.helper.make_node("Sub", ["one", "side_right"], ["side_left"]),
        onnx.helper.make_node("Mul", ["right_of_dot", "j_lt_c1"], ["gap_r"]),
        onnx.helper.make_node("Mul", ["left_of_dot", "j_gt_c1"], ["gap_l"]),
        onnx.helper.make_node("Mul", ["gap_r", "side_right"], ["gap_r_sel"]),
        onnx.helper.make_node("Mul", ["gap_l", "side_left"], ["gap_l_sel"]),
        onnx.helper.make_node("Add", ["gap_r_sel", "gap_l_sel"], ["gap"]),
        # Mirrored ray rows: dot-row indicator shifted by t2 - t1.
        onnx.helper.make_node("ReduceSum", ["d8"], ["dotrow_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["dotrow_raw"], ["dotrow"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["t2", "t1"], ["delta"]),
        onnx.helper.make_node("Sub", ["iota_r", "iota_c"], ["imj"]),
        onnx.helper.make_node("Sub", ["imj", "delta"], ["sh_off"]),
        onnx.helper.make_node("Mul", ["sh_off", "sh_off"], ["sh_sq"]),
        onnx.helper.make_node("Sub", ["one", "sh_sq"], ["sh_raw"]),
        onnx.helper.make_node("Relu", ["sh_raw"], ["shift_m"]),
        onnx.helper.make_node("MatMul", ["shift_m", "dotrow"], ["rayrow"]),
        # Ray = mirrored rows minus wall2's column, inside the grid.
        onnx.helper.make_node("Sub", ["iota_c", "c2"], ["c2d"]),
        onnx.helper.make_node("Mul", ["c2d", "c2d"], ["c2sq"]),
        onnx.helper.make_node("Sub", ["one", "c2sq"], ["c2_raw"]),
        onnx.helper.make_node("Relu", ["c2_raw"], ["c2_onehot"]),
        onnx.helper.make_node("Sub", ["one", "c2_onehot"], ["not_c2"]),
        onnx.helper.make_node("Mul", ["rayrow", "not_c2"], ["ray_cols"]),
        onnx.helper.make_node("Mul", ["ray_cols", "present"], ["ray"]),
        # Compose channels in the working frame.
        onnx.helper.make_node("Add", ["gap", "ray"], ["eights_raw"]),
        onnx.helper.make_node("Clip", ["eights_raw"], ["eights"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "gap"], ["no_gap"]),
        onnx.helper.make_node("Sub", ["no_gap", "ray"], ["no_gap_ray"]),
        onnx.helper.make_node("Mul", ["x0", "no_gap_ray"], ["bg_plane"]),
        onnx.helper.make_node("Mul", ["w2", "onehot_2"], ["ch2"]),
        onnx.helper.make_node("Mul", ["d8", "onehot_4"], ["ch4"]),
        onnx.helper.make_node("Mul", ["eights", "onehot_8"], ["ch8"]),
        onnx.helper.make_node("Mul", ["bg_plane", "onehot_bg"], ["ch0"]),
        onnx.helper.make_node("Add", ["ch2", "ch4"], ["ch24"]),
        onnx.helper.make_node("Add", ["ch8", "ch0"], ["ch80"]),
        onnx.helper.make_node("Add", ["ch24", "ch80"], ["out_w"]),
        # Undo the orientation blend.
        onnx.helper.make_node("Transpose", ["out_w"], ["out_t"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("Mul", ["out_w", "f_vert"], ["out_v_sel"]),
        onnx.helper.make_node("Mul", ["out_t", "f_horz"], ["out_h_sel"]),
        onnx.helper.make_node("Add", ["out_v_sel", "out_h_sel"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "wall_ray_mirror", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> WallRayResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = WallRayResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_wall_ray_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return WallRayResult(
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
    run_dir = args.work_dir / f"wall_ray_mirror_{timestamp}"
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
