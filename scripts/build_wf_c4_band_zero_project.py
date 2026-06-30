#!/usr/bin/env python3
"""Band zero-projection ONNX templates (task 202 family).

Rule family: the grid is partitioned into solid stripes (bands) of one color
each. Bands span the full grid in their long direction. Each band contains a
few background (color-0) holes. The output projects every hole across its
band: for horizontal bands a hole at column c spreads to the whole column c
within that band; for vertical bands a hole at row r spreads to the whole row
r within that band.

Generalizing computation (all dynamic from the input):
- A cell is a hole iff its color-0 channel is 1 (padding is all-zero).
- The band-color of a row/column is its unique nonzero color (one-hot, 9 ch).
- For horizontal bands: for each band color k and column c, mark column c if a
  hole sits in a row of band color k; then any row of band color k gets a 0 at
  column c. Vertical bands are the transpose. Orientation is detected in-graph
  by the maximum number of distinct colors per row.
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
class Result:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    H, W = grid.shape
    active = grid != 0
    row_uniform = True
    for r in range(H):
        if active[r].any() and len(set(grid[r][active[r]].tolist())) > 1:
            row_uniform = False
            break
    out = grid.copy()
    if row_uniform:
        rowband = np.array(
            [grid[r][active[r]][0] if active[r].any() else 0 for r in range(H)]
        )
        for c in range(W):
            bands = set(
                int(rowband[r]) for r in range(H) if grid[r, c] == 0 and active[r].any()
            )
            bands.discard(0)
            for r in range(H):
                if rowband[r] in bands and rowband[r] != 0:
                    out[r, c] = 0
    else:
        colband = np.array(
            [
                grid[:, c][grid[:, c] != 0][0] if (grid[:, c] != 0).any() else 0
                for c in range(W)
            ]
        )
        for r in range(H):
            bands = set(
                int(colband[c])
                for c in range(W)
                if grid[r, c] == 0 and (grid[:, c] != 0).any()
            )
            bands.discard(0)
            for c in range(W):
                if colband[c] in bands and colband[c] != 0:
                    out[r, c] = 0
    return out


def detect_rule(examples: list[dict]) -> str | None:
    saw_h = saw_v = False
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "shapes differ"
        p = predict(i)
        if p is None or not np.array_equal(p, o):
            return "not a band zero-projection instance"
    return None


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    # channel selectors
    sel0 = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel0[0, 0, 0, 0] = 1.0  # color-0 channel
    selnz = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    selnz[0, 0, 0, 0] = 0.0  # nonzero channels 1..9

    initializers = [
        numpy_helper.from_array(sel0, name="sel0"),
        numpy_helper.from_array(selnz, name="selnz"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]

    nodes = [
        # hole marker: color-0 channel (padding is all-zero so its ch0 is 0)
        onnx.helper.make_node("Mul", ["input", "sel0"], ["hole_c"]),
        onnx.helper.make_node("ReduceSum", ["hole_c"], ["hole"], axes=[1], keepdims=1),  # (1,1,30,30)
        # band one-hot per cell (nonzero channels only)
        onnx.helper.make_node("Mul", ["input", "selnz"], ["band"]),  # (1,10,30,30) ch0=0
        # present (active cells)
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),  # (1,1,30,30)
    ]

    # ---- horizontal-band branch ----
    nodes += [
        # rowband[k,r] = does color k appear in row r
        onnx.helper.make_node("ReduceMax", ["band"], ["rowband"], axes=[3], keepdims=1),  # (1,10,30,1)
        # hit_h[k,c] = exists row r of band color k with a hole at column c
        # product hole(1,1,30,30) * rowband(1,10,30,1) -> (1,10,30,30); max over rows
        onnx.helper.make_node("Mul", ["hole", "rowband"], ["hbr"]),  # (1,10,30,30)
        onnx.helper.make_node("ReduceMax", ["hbr"], ["hit_h"], axes=[2], keepdims=1),  # (1,10,1,30)
        # out0_h[r,c] = exists k with rowband[k,r] & hit_h[k,c]
        onnx.helper.make_node("Mul", ["rowband", "hit_h"], ["oh_k"]),  # (1,10,30,30)
        onnx.helper.make_node("ReduceMax", ["oh_k"], ["out0_h"], axes=[1], keepdims=1),  # (1,1,30,30)
    ]

    # ---- vertical-band branch ----
    nodes += [
        # colband[k,c] = does color k appear in column c
        onnx.helper.make_node("ReduceMax", ["band"], ["colband"], axes=[2], keepdims=1),  # (1,10,1,30)
        # hit_v[k,r] = exists column c of band color k with a hole at row r
        onnx.helper.make_node("Mul", ["hole", "colband"], ["hbc"]),  # (1,10,30,30)
        onnx.helper.make_node("ReduceMax", ["hbc"], ["hit_v"], axes=[3], keepdims=1),  # (1,10,30,1)
        onnx.helper.make_node("Mul", ["colband", "hit_v"], ["ov_k"]),  # (1,10,30,30)
        onnx.helper.make_node("ReduceMax", ["ov_k"], ["out0_v"], axes=[1], keepdims=1),  # (1,1,30,30)
    ]

    # ---- orientation flag (vertical if some row has >1 distinct color) ----
    nodes += [
        onnx.helper.make_node("ReduceSum", ["rowband"], ["distinct_r"], axes=[1], keepdims=1),  # (1,1,30,1)
        onnx.helper.make_node("ReduceMax", ["distinct_r"], ["maxdist"], axes=[2, 3], keepdims=1),  # (1,1,1,1)
        onnx.helper.make_node("Sub", ["maxdist", "one"], ["vexcess"]),
        onnx.helper.make_node("Clip", ["vexcess"], ["vflag"], min=0.0, max=1.0),  # 1 if vertical
        onnx.helper.make_node("Sub", ["one", "vflag"], ["hflag"]),
    ]

    # ---- select branch and combine ----
    nodes += [
        onnx.helper.make_node("Mul", ["out0_h", "hflag"], ["sel_h"]),
        onnx.helper.make_node("Mul", ["out0_v", "vflag"], ["sel_v"]),
        onnx.helper.make_node("Add", ["sel_h", "sel_v"], ["out0_raw"]),
        onnx.helper.make_node("Clip", ["out0_raw"], ["out0c"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["out0c", "present"], ["out0"]),  # (1,1,30,30) restrict to active
        # output = input*(1-out0) + sel0*out0
        onnx.helper.make_node("Sub", ["one", "out0"], ["keep"]),
        onnx.helper.make_node("Mul", ["input", "keep"], ["kept"]),
        onnx.helper.make_node("Mul", ["sel0", "out0"], ["zeroed"]),
        onnx.helper.make_node("Add", ["kept", "zeroed"], ["output"]),
    ]

    graph = onnx.helper.make_graph(nodes, "band_zero_project", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> Result:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data.get("arc-gen", [])
    reason = detect_rule(examples)
    if reason is not None:
        return Result(task=task_num, status="skip", reason=reason)
    model = make_model()
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(model, model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as e:  # noqa: BLE001
        model_path.unlink(missing_ok=True)
        return Result(task=task_num, status="fail", reason=str(e))
    return Result(
        task=task_num,
        status="ok",
        examples=len(examples),
        memory=memory,
        params=params,
        estimated_points=points,
        model_path=str(model_path),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-ids", type=int, nargs="*", default=[202])
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "wf_c4_band_zero_project"))
    args = ap.parse_args()
    raw = ROOT / "data" / "raw" / "neurogolf-2026"
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    results = []
    for tid in args.task_ids:
        tp = raw / f"task{tid:03d}.json"
        if not tp.exists():
            results.append(Result(task=tid, status="missing"))
            continue
        results.append(build_task(tp, model_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = out_dir / "metrics.json"
    metrics.write_text(json.dumps([asdict(r) for r in results], indent=2))
    for r in results:
        print(r)
    print("metrics:", metrics)


if __name__ == "__main__":
    main()
