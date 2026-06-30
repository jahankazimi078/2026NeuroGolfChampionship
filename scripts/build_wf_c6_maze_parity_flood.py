#!/usr/bin/env python3
"""Maze parity 2-coloring flood ONNX template (task 286 family).

Rule family: an 8-walled maze whose 0-corridors are flood-filled with two
marker colors alternating by BFS-distance parity. The input has exactly two
non-{0,8} marker colors; one of them (the "center" seed, chosen as the marker
with the smallest cell count, ties broken by smallest color index) is the
even-parity origin. A 4-connected synchronous flood through all non-wall
(non-8) cells colours every reachable cell by the parity of its BFS distance
from the seed: even -> center colour, odd -> the other marker colour. Walls
(8) and unreachable corridor cells are left unchanged.

In-graph implementation:
- counts per channel via ReduceSum over spatial axes; center channel selected
  as argmin of key = count*100 + index over present marker channels (others
  set to a large constant), realised with ReduceMin + int Equal.
- two parity masks e,o grown for 80 synchronous rounds:
    o <- clip(o + cross_conv(e), 0,1) * passable * (1-e)
    e <- clip(e + cross_conv(o), 0,1) * passable * (1-o)
  (cross_conv is the 4-neighbour dilation; max BFS depth observed is 77.)
- output one-hot rebuilt: center channel <- e, other channel <- o,
  channel 8 <- walls, channel 0 <- passable & unreached.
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
ITERATIONS = 80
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


def _dilate(m: np.ndarray) -> np.ndarray:
    out = np.zeros_like(m)
    out[1:, :] += m[:-1, :]
    out[:-1, :] += m[1:, :]
    out[:, 1:] += m[:, :-1]
    out[:, :-1] += m[:, 1:]
    return out


def _np_solve(inp: np.ndarray) -> np.ndarray | None:
    cnts = np.array([(inp == c).sum() for c in range(10)], dtype=np.float64)
    markers = [c for c in range(10) if c not in (0, 8) and cnts[c] > 0]
    if len(markers) != 2:
        return None
    key = {c: cnts[c] * 100 + c for c in markers}
    center = min(key, key=key.get)
    other = [c for c in markers if c != center][0]
    passable = (inp != 8).astype(np.float32)
    e = (inp == center).astype(np.float32)
    o = np.zeros_like(e)
    for _ in range(ITERATIONS):
        no = np.clip(o + _dilate(e), 0, 1) * passable * (1 - e)
        ne = np.clip(e + _dilate(o), 0, 1) * passable * (1 - o)
        e, o = ne, no
    pred = inp.copy()
    pred[e > 0.5] = center
    pred[o > 0.5] = other
    return pred


def detect(examples: list[dict]) -> tuple[bool, str]:
    for ex in examples:
        grid, expected = np.array(ex["input"]), np.array(ex["output"])
        if grid.shape != expected.shape:
            return False, "shape mismatch"
        pred = _np_solve(grid)
        if pred is None:
            return False, "marker count != 2"
        if not np.array_equal(pred, expected):
            return False, "numpy rule mismatch"
    return True, ""


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    marker_mask = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    for c in range(CHANNELS):
        if c not in (0, 8):
            marker_mask[0, c, 0, 0] = 1.0
    idx_vec = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    for c in range(CHANNELS):
        idx_vec[0, c, 0, 0] = float(c)
    wall_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    wall_sel[0, 8, 0, 0] = 1.0
    zero_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    zero_sel[0, 0, 0, 0] = 1.0
    cross = np.zeros((1, 1, 3, 3), dtype=np.float32)
    cross[0, 0, 0, 1] = cross[0, 0, 1, 0] = cross[0, 0, 1, 2] = cross[0, 0, 2, 1] = 1.0
    hundred = np.asarray(100.0, dtype=np.float32)
    big = np.asarray(1.0e9, dtype=np.float32)
    one_const = np.ones((1, 1, 1, 1), dtype=np.float32)

    inits = [
        numpy_helper.from_array(marker_mask, name="marker_mask"),
        numpy_helper.from_array(idx_vec, name="idx_vec"),
        numpy_helper.from_array(wall_sel, name="wall_sel"),
        numpy_helper.from_array(zero_sel, name="zero_sel"),
        numpy_helper.from_array(cross, name="W_cross"),
        numpy_helper.from_array(hundred, name="hundred"),
        numpy_helper.from_array(big, name="big"),
        numpy_helper.from_array(one_const, name="one_const"),
    ]

    nodes = [
        # present and wall masks
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "wall_sel"], ["wall_oh"]),
        onnx.helper.make_node("ReduceSum", ["wall_oh"], ["wall"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "wall"], ["passable"]),
        # per-channel counts -> center selection key
        onnx.helper.make_node("ReduceSum", ["input"], ["cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["cnt"], ["cnt_pos"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["cnt_pos", "marker_mask"], ["present_marker"]),
        onnx.helper.make_node("Mul", ["cnt", "hundred"], ["cnt100"]),
        onnx.helper.make_node("Add", ["cnt100", "idx_vec"], ["key_raw"]),
        # key = present_marker*key_raw + (1-present_marker)*big
        onnx.helper.make_node("Mul", ["present_marker", "key_raw"], ["key_a"]),
        onnx.helper.make_node("Sub", ["one_const", "present_marker"], ["not_pm_marker"]),
        onnx.helper.make_node("Mul", ["not_pm_marker", "big"], ["key_b"]),
        onnx.helper.make_node("Add", ["key_a", "key_b"], ["key"]),
        onnx.helper.make_node("ReduceMin", ["key"], ["minkey"], axes=[1], keepdims=1),
        # is_center = (key == minkey) via int64 Equal
        onnx.helper.make_node("Cast", ["key"], ["key_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", ["minkey"], ["minkey_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Equal", ["key_i", "minkey_i"], ["is_center_b"]),
        onnx.helper.make_node("Cast", ["is_center_b"], ["is_center"], to=onnx.TensorProto.FLOAT),
        # is_other = present_marker * (1 - is_center)
        onnx.helper.make_node("Sub", ["one_const", "is_center"], ["not_center"]),
        onnx.helper.make_node("Mul", ["present_marker", "not_center"], ["is_other"]),
        # seed even mask from center channel
        onnx.helper.make_node("Mul", ["input", "is_center"], ["seed_oh"]),
        onnx.helper.make_node("ReduceSum", ["seed_oh"], ["e_0"], axes=[1], keepdims=1),
        # initial odd mask = zeros
        onnx.helper.make_node("Sub", ["passable", "passable"], ["o_0"]),
    ]

    e_prev, o_prev = "e_0", "o_0"
    for it in range(1, ITERATIONS + 1):
        e, o = f"e_{it}", f"o_{it}"
        nodes += [
            # 1 - e_prev, 1 - o_prev (synchronous update uses previous masks)
            onnx.helper.make_node("Sub", ["one_const", e_prev], [f"nme_{it}"]),
            onnx.helper.make_node("Sub", ["one_const", o_prev], [f"nmo_{it}"]),
            # grow odd from even: o = clip(o + cross(e),0,1) * passable * (1-e)
            onnx.helper.make_node("Conv", [e_prev, "W_cross"], [f"de_{it}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Add", [o_prev, f"de_{it}"], [f"oa_{it}"]),
            onnx.helper.make_node("Clip", [f"oa_{it}"], [f"oc_{it}"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"oc_{it}", "passable"], [f"op_{it}"]),
            onnx.helper.make_node("Mul", [f"op_{it}", f"nme_{it}"], [o]),
            # grow even from odd: e = clip(e + cross(o),0,1) * passable * (1-o)
            onnx.helper.make_node("Conv", [o_prev, "W_cross"], [f"do_{it}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Add", [e_prev, f"do_{it}"], [f"ea_{it}"]),
            onnx.helper.make_node("Clip", [f"ea_{it}"], [f"ec_{it}"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"ec_{it}", "passable"], [f"ep_{it}"]),
            onnx.helper.make_node("Mul", [f"ep_{it}", f"nmo_{it}"], [e]),
        ]
        e_prev, o_prev = e, o

    # Rebuild output one-hot.
    # center channel <- e, other channel <- o, channel 8 <- wall,
    # channel 0 <- passable & unreached (1-e-o).
    nodes += [
        onnx.helper.make_node("Mul", [e_prev, "is_center"], ["out_e"]),
        onnx.helper.make_node("Mul", [o_prev, "is_other"], ["out_o"]),
        onnx.helper.make_node("Mul", ["wall", "wall_sel"], ["out_wall"]),
        onnx.helper.make_node("Add", [e_prev, o_prev], ["eo"]),
        onnx.helper.make_node("Sub", ["passable", "eo"], ["corridor0"]),
        onnx.helper.make_node("Mul", ["corridor0", "zero_sel"], ["out0"]),
        onnx.helper.make_node("Add", ["out_e", "out_o"], ["sum1"]),
        onnx.helper.make_node("Add", ["sum1", "out_wall"], ["sum2"]),
        onnx.helper.make_node("Add", ["sum2", "out0"], ["output"]),
    ]

    graph = onnx.helper.make_graph(nodes, "maze_parity_flood", [input_info], [output_info], inits)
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
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = Result(task=task_num, status="unsolved", examples=len(examples))
    ok, reason = detect(examples)
    if not ok:
        result.reason = reason
        return result
    model = make_model()
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(model, model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001
        result.status = "error"
        result.reason = str(exc)
        if model_path.exists():
            model_path.unlink()
        return result
    result.status = "solved"
    result.memory = memory
    result.params = params
    result.estimated_points = points
    result.model_path = str(model_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-ids", type=int, nargs="*", default=[286])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) if args.out else ROOT / "data" / "processed" / f"wf_c6_maze_parity_{stamp}"
    model_dir = out_dir / "models"
    raw_dir = ROOT / "data" / "raw" / "neurogolf-2026"

    results = []
    for tid in args.task_ids:
        tp = raw_dir / f"task{tid:03d}.json"
        if not tp.exists():
            continue
        r = build_task(tp, model_dir)
        results.append(asdict(r))
        print(r)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print("metrics:", out_dir / "metrics.json")


if __name__ == "__main__":
    main()
