#!/usr/bin/env python3
"""Dynamic rectangle crop/reposition paradigms for tasks 170 and 216.

Both models compute a rectangle in-graph and move its variable-size contents to
output coordinate (0, 0).  Extraction uses dynamic one-hot row/column matrices:
M[o, s] = relu(1 - (s - (origin + o * stride))^2).

Task 216 selects the solid 1/2 rectangle containing the most color-2 cells.
Task 170 finds the dense palette component, crops it, samples the dominant-color
macro-tile grid, and masks the palette by that sampled occupancy pattern.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "neurogolf-2026"
UTILS_DIR = DATA_DIR / "neurogolf_utils"
OUT_DIR = ROOT / "data" / "processed" / "wf2_dynamic_crop_reposition"
MODEL_DIR = OUT_DIR / "models"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as U  # noqa: E402

H = W = 30
C = 10
DILATIONS = (1, 2, 4, 8, 16)
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class Result:
    task: int
    status: str
    rule: str
    examples: int
    wrong_count: int | None = None
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    seen = np.zeros_like(mask, dtype=bool)
    answer: list[list[tuple[int, int]]] = []
    for rr, cc in np.argwhere(mask):
        r, c = int(rr), int(cc)
        if seen[r, c]:
            continue
        seen[r, c] = True
        stack = [(r, c)]
        comp: list[tuple[int, int]] = []
        while stack:
            x, y = stack.pop()
            comp.append((x, y))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                u, v = x + dx, y + dy
                if 0 <= u < mask.shape[0] and 0 <= v < mask.shape[1] and mask[u, v] and not seen[u, v]:
                    seen[u, v] = True
                    stack.append((u, v))
        answer.append(comp)
    return answer


def predict216(grid: np.ndarray) -> np.ndarray | None:
    candidates: list[tuple[int, np.ndarray]] = []
    for comp in components(grid != 0):
        rs = [r for r, _ in comp]
        cs = [c for _, c in comp]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        sub = grid[r0 : r1 + 1, c0 : c1 + 1]
        if not np.all((sub == 1) | (sub == 2)):
            return None
        candidates.append((int(np.sum(sub == 2)), sub))
    if not candidates:
        return None
    best = max(score for score, _ in candidates)
    winners = [sub for score, sub in candidates if score == best]
    return winners[0] if len(winners) == 1 else None


def segmented_total_numpy(values: np.ndarray, gate: np.ndarray, axis: int) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.int64)
    if axis == 1:
        for r in range(gate.shape[0]):
            c = 0
            while c < gate.shape[1]:
                if not gate[r, c]:
                    c += 1
                    continue
                e = c
                while e < gate.shape[1] and gate[r, e]:
                    e += 1
                out[r, c:e] = int(values[r, c:e].sum())
                c = e
    else:
        for c in range(gate.shape[1]):
            r = 0
            while r < gate.shape[0]:
                if not gate[r, c]:
                    r += 1
                    continue
                e = r
                while e < gate.shape[0] and gate[e, c]:
                    e += 1
                out[r:e, c] = int(values[r:e, c].sum())
                r = e
    return out


def predict170(grid: np.ndarray) -> np.ndarray | None:
    counts = np.bincount(grid.ravel(), minlength=C)
    counts[0] = 0
    dominant = int(np.argmax(counts))
    if counts[dominant] <= 0 or int(np.sum(counts == counts[dominant])) != 1:
        return None
    nonzero = grid != 0
    seed = nonzero & (grid != dominant)
    if not seed.any():
        return None
    row_hit = segmented_total_numpy(seed, nonzero, axis=1) > 0
    palette_mask = segmented_total_numpy(row_hit, nonzero, axis=0) > 0
    rr, cc = np.where(palette_mask)
    r0, r1, c0, c1 = int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max())
    palette = grid[r0 : r1 + 1, c0 : c1 + 1]
    if palette.shape[0] != palette.shape[1] or not np.all(palette != 0):
        return None
    n = palette.shape[0]
    macro = (grid == dominant) & ~palette_mask
    rr, cc = np.where(macro)
    if not len(rr):
        return None
    mr0, mr1, mc0, mc1 = int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max())
    mh, mw = mr1 - mr0 + 1, mc1 - mc0 + 1
    if mh != mw or mh % n:
        return None
    stride = mh // n
    occupancy = np.asarray(
        [[macro[mr0 + i * stride, mc0 + j * stride] for j in range(n)] for i in range(n)], dtype=bool
    )
    out = palette.copy()
    out[~occupancy] = 0
    return out


def detect(task: int, examples: list[dict]) -> str | None:
    predictor = predict216 if task == 216 else predict170
    for index, ex in enumerate(examples):
        inp = np.asarray(ex["input"], dtype=np.int64)
        expected = np.asarray(ex["output"], dtype=np.int64)
        predicted = predictor(inp)
        if predicted is None or not np.array_equal(predicted, expected):
            return f"numpy rule mismatch at example {index}"
    return None


def init_common() -> list[onnx.TensorProto]:
    fg_channels = np.ones((1, C, 1, 1), dtype=np.float32)
    fg_channels[:, 0] = 0.0
    onehot_bg = np.zeros((1, C, 1, 1), dtype=np.float32)
    onehot_bg[:, 0] = 1.0
    return [
        numpy_helper.from_array(fg_channels, name="fg_channels"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.arange(H, dtype=np.float32).reshape(1, 1, H, 1), name="row_out"),
        numpy_helper.from_array(np.arange(H, dtype=np.float32).reshape(1, 1, 1, H), name="row_src"),
        numpy_helper.from_array(np.arange(W, dtype=np.float32).reshape(1, 1, W, 1), name="col_src"),
        numpy_helper.from_array(np.arange(W, dtype=np.float32).reshape(1, 1, 1, W), name="col_out"),
        numpy_helper.from_array(np.asarray([1.0, 0.0, 0.0], dtype=np.float32).reshape(1, 1, 1, 3), name="h_prev_w"),
        numpy_helper.from_array(np.asarray([0.0, 0.0, 1.0], dtype=np.float32).reshape(1, 1, 1, 3), name="h_next_w"),
        numpy_helper.from_array(np.asarray([1.0, 0.0, 0.0], dtype=np.float32).reshape(1, 1, 3, 1), name="v_prev_w"),
        numpy_helper.from_array(np.asarray([0.0, 0.0, 1.0], dtype=np.float32).reshape(1, 1, 3, 1), name="v_next_w"),
    ]


def shift(nodes: list[onnx.NodeProto], x: str, out: str, axis: str, direction: str, d: int) -> str:
    if axis == "h":
        weight = "h_prev_w" if direction == "prev" else "h_next_w"
        pads = [0, d, 0, d]
        dilations = [1, d]
    else:
        weight = "v_prev_w" if direction == "prev" else "v_next_w"
        pads = [d, 0, d, 0]
        dilations = [d, 1]
    nodes.append(onnx.helper.make_node("Conv", [x, weight], [out], pads=pads, dilations=dilations))
    return out


def segmented_prefix(
    nodes: list[onnx.NodeProto], values: str, gate: str, axis: str, direction: str, prefix: str
) -> str:
    total = values
    reach = gate
    for d in DILATIONS:
        sr = shift(nodes, reach, f"{prefix}_sr{d}", axis, direction, d)
        sg = shift(nodes, gate, f"{prefix}_sg{d}", axis, direction, d)
        sv = shift(nodes, total, f"{prefix}_sv{d}", axis, direction, d)
        pair = f"{prefix}_q{d}"
        connect = f"{prefix}_connect{d}"
        addend = f"{prefix}_a{d}"
        new_total = f"{prefix}_s{d}"
        # `reach` covers the d cells immediately behind the current cell.
        # Adding the block at offset d only needs those cells plus its nearest
        # source cell to be present; requiring the whole shifted reach block
        # would incorrectly truncate totals near a component boundary.
        nodes.append(onnx.helper.make_node("Mul", [reach, sg], [connect]))
        nodes.append(onnx.helper.make_node("Mul", [reach, sr], [pair]))
        nodes.append(onnx.helper.make_node("Mul", [sv, connect], [addend]))
        nodes.append(onnx.helper.make_node("Add", [total, addend], [new_total]))
        reach, total = pair, new_total
    return total


def segmented_total(nodes: list[onnx.NodeProto], values: str, gate: str, axis: str, prefix: str) -> str:
    forward = segmented_prefix(nodes, values, gate, axis, "prev", f"{prefix}_f")
    backward = segmented_prefix(nodes, values, gate, axis, "next", f"{prefix}_b")
    both = f"{prefix}_both"
    out = f"{prefix}_total"
    nodes.append(onnx.helper.make_node("Add", [forward, backward], [both]))
    nodes.append(onnx.helper.make_node("Sub", [both, values], [out]))
    return out


def bbox_stats(nodes: list[onnx.NodeProto], mask: str, prefix: str) -> tuple[str, str, str, str]:
    row_raw, row_any = f"{prefix}_row_raw", f"{prefix}_row_any"
    col_raw, col_any = f"{prefix}_col_raw", f"{prefix}_col_any"
    nodes.append(onnx.helper.make_node("ReduceSum", [mask], [row_raw], axes=[3], keepdims=1))
    nodes.append(onnx.helper.make_node("Clip", [row_raw], [row_any], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("ReduceSum", [mask], [col_raw], axes=[2], keepdims=1))
    nodes.append(onnx.helper.make_node("Clip", [col_raw], [col_any], min=0.0, max=1.0))
    prev_r = shift(nodes, row_any, f"{prefix}_prev_r", "v", "prev", 1)
    prev_c = shift(nodes, col_any, f"{prefix}_prev_c", "h", "prev", 1)
    not_prev_r, not_prev_c = f"{prefix}_not_prev_r", f"{prefix}_not_prev_c"
    start_r, start_c = f"{prefix}_start_r", f"{prefix}_start_c"
    weighted_r, weighted_c = f"{prefix}_weighted_r", f"{prefix}_weighted_c"
    r0, c0, height, width = f"{prefix}_r0", f"{prefix}_c0", f"{prefix}_h", f"{prefix}_w"
    nodes.append(onnx.helper.make_node("Sub", ["one", prev_r], [not_prev_r]))
    nodes.append(onnx.helper.make_node("Sub", ["one", prev_c], [not_prev_c]))
    nodes.append(onnx.helper.make_node("Mul", [row_any, not_prev_r], [start_r]))
    nodes.append(onnx.helper.make_node("Mul", [col_any, not_prev_c], [start_c]))
    nodes.append(onnx.helper.make_node("Mul", [start_r, "row_out"], [weighted_r]))
    nodes.append(onnx.helper.make_node("Mul", [start_c, "col_out"], [weighted_c]))
    nodes.append(onnx.helper.make_node("ReduceSum", [weighted_r], [r0], keepdims=1))
    nodes.append(onnx.helper.make_node("ReduceSum", [weighted_c], [c0], keepdims=1))
    nodes.append(onnx.helper.make_node("ReduceSum", [row_any], [height], keepdims=1))
    nodes.append(onnx.helper.make_node("ReduceSum", [col_any], [width], keepdims=1))
    return r0, c0, height, width


def selection_matrices(
    nodes: list[onnx.NodeProto], r0: str, c0: str, height: str, width: str, prefix: str, stride: str | None = None
) -> tuple[str, str, str]:
    if stride is None:
        row_offset, col_offset = "row_out", "col_out"
    else:
        row_offset, col_offset = f"{prefix}_row_step", f"{prefix}_col_step"
        nodes.append(onnx.helper.make_node("Mul", ["row_out", stride], [row_offset]))
        nodes.append(onnx.helper.make_node("Mul", ["col_out", stride], [col_offset]))
    row_target, col_target = f"{prefix}_row_target", f"{prefix}_col_target"
    row_diff, col_diff = f"{prefix}_row_diff", f"{prefix}_col_diff"
    row_sq, col_sq = f"{prefix}_row_sq", f"{prefix}_col_sq"
    row_raw, col_raw = f"{prefix}_row_raw", f"{prefix}_col_raw"
    active_r_raw, active_c_raw = f"{prefix}_active_r_raw", f"{prefix}_active_c_raw"
    active_r, active_c, inside = f"{prefix}_active_r", f"{prefix}_active_c", f"{prefix}_inside"
    mrow0, mcol0, mrow, mcol = f"{prefix}_mrow0", f"{prefix}_mcol0", f"{prefix}_mrow", f"{prefix}_mcol"
    nodes.append(onnx.helper.make_node("Add", [r0, row_offset], [row_target]))
    nodes.append(onnx.helper.make_node("Add", [c0, col_offset], [col_target]))
    nodes.append(onnx.helper.make_node("Sub", ["row_src", row_target], [row_diff]))
    nodes.append(onnx.helper.make_node("Sub", ["col_src", col_target], [col_diff]))
    nodes.append(onnx.helper.make_node("Mul", [row_diff, row_diff], [row_sq]))
    nodes.append(onnx.helper.make_node("Mul", [col_diff, col_diff], [col_sq]))
    nodes.append(onnx.helper.make_node("Sub", ["one", row_sq], [row_raw]))
    nodes.append(onnx.helper.make_node("Sub", ["one", col_sq], [col_raw]))
    nodes.append(onnx.helper.make_node("Relu", [row_raw], [mrow0]))
    nodes.append(onnx.helper.make_node("Relu", [col_raw], [mcol0]))
    nodes.append(onnx.helper.make_node("Sub", [height, "row_out"], [active_r_raw]))
    nodes.append(onnx.helper.make_node("Sub", [width, "col_out"], [active_c_raw]))
    nodes.append(onnx.helper.make_node("Clip", [active_r_raw], [active_r], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("Clip", [active_c_raw], [active_c], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("Mul", [active_r, active_c], [inside]))
    nodes.append(onnx.helper.make_node("Mul", [mrow0, active_r], [mrow]))
    nodes.append(onnx.helper.make_node("Mul", [mcol0, active_c], [mcol]))
    return mrow, mcol, inside


def extract(nodes: list[onnx.NodeProto], x: str, mrow: str, mcol: str, prefix: str) -> str:
    rows, out = f"{prefix}_rows", f"{prefix}_out"
    nodes.append(onnx.helper.make_node("MatMul", [mrow, x], [rows]))
    nodes.append(onnx.helper.make_node("MatMul", [rows, mcol], [out]))
    return out


def model216() -> onnx.ModelProto:
    inp = onnx.helper.make_tensor_value_info("input", U._DATA_TYPE, U._GRID_SHAPE)
    out = onnx.helper.make_tensor_value_info("output", U._DATA_TYPE, U._GRID_SHAPE)
    initializers = init_common() + [
        numpy_helper.from_array(np.asarray([1, 2], dtype=np.int64), name="idx12"),
        numpy_helper.from_array(np.asarray([2], dtype=np.int64), name="idx2"),
    ]
    nodes: list[onnx.NodeProto] = [
        onnx.helper.make_node("Gather", ["input", "idx12"], ["fg_ch"], axis=1),
        onnx.helper.make_node("ReduceSum", ["fg_ch"], ["fg"], axes=[1], keepdims=1),
        onnx.helper.make_node("Gather", ["input", "idx2"], ["two"], axis=1),
    ]
    row_counts = segmented_total(nodes, "two", "fg", "h", "t216_h")
    component_counts = segmented_total(nodes, row_counts, "fg", "v", "t216_v")
    nodes.extend(
        [
            onnx.helper.make_node("ReduceMax", [component_counts], ["max_count"], axes=[2, 3], keepdims=1),
            onnx.helper.make_node("Sub", [component_counts, "max_count"], ["max_diff"]),
            onnx.helper.make_node("Mul", ["max_diff", "max_diff"], ["max_sq"]),
            onnx.helper.make_node("Sub", ["one", "max_sq"], ["winner_raw"]),
            onnx.helper.make_node("Relu", ["winner_raw"], ["winner_eq"]),
            onnx.helper.make_node("Mul", ["winner_eq", "fg"], ["winner"]),
        ]
    )
    r0, c0, height, width = bbox_stats(nodes, "winner", "win")
    mrow, mcol, _ = selection_matrices(nodes, r0, c0, height, width, "crop")
    cropped = extract(nodes, "input", mrow, mcol, "crop")
    nodes.append(onnx.helper.make_node("Identity", [cropped], ["output"]))
    graph = onnx.helper.make_graph(nodes, "task216_dynamic_component_crop", [inp], [out], initializers)
    return onnx.helper.make_model(graph, ir_version=U._IR_VERSION, opset_imports=U._OPSET_IMPORTS)


def model170() -> onnx.ModelProto:
    inp = onnx.helper.make_tensor_value_info("input", U._DATA_TYPE, U._GRID_SHAPE)
    out = onnx.helper.make_tensor_value_info("output", U._DATA_TYPE, U._GRID_SHAPE)
    initializers = init_common()
    nodes: list[onnx.NodeProto] = [
        onnx.helper.make_node("Mul", ["input", "fg_channels"], ["fg_input"]),
        onnx.helper.make_node("ReduceSum", ["fg_input"], ["nonzero"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["fg_input"], ["channel_counts"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["channel_counts"], ["dominant_count"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["channel_counts", "dominant_count"], ["dom_diff"]),
        onnx.helper.make_node("Mul", ["dom_diff", "dom_diff"], ["dom_sq"]),
        onnx.helper.make_node("Sub", ["one", "dom_sq"], ["dom_raw"]),
        onnx.helper.make_node("Relu", ["dom_raw"], ["dom_channels"]),
        onnx.helper.make_node("Mul", ["input", "dom_channels"], ["dom_input"]),
        onnx.helper.make_node("ReduceSum", ["dom_input"], ["dominant"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["nonzero", "dominant"], ["palette_seed"]),
    ]
    palette_row_score = segmented_total(nodes, "palette_seed", "nonzero", "h", "pal_h")
    nodes.append(onnx.helper.make_node("Clip", [palette_row_score], ["palette_row_hit"], min=0.0, max=1.0))
    palette_score = segmented_total(nodes, "palette_row_hit", "nonzero", "v", "pal_v")
    nodes.append(onnx.helper.make_node("Clip", [palette_score], ["palette_mask"], min=0.0, max=1.0))
    pr0, pc0, nrows, ncols = bbox_stats(nodes, "palette_mask", "pal")
    prow, pcol, inside = selection_matrices(nodes, pr0, pc0, nrows, ncols, "palette_crop")
    palette = extract(nodes, "input", prow, pcol, "palette_crop")
    nodes.extend(
        [
            onnx.helper.make_node("Sub", ["one", "palette_mask"], ["not_palette"]),
            onnx.helper.make_node("Mul", ["dominant", "not_palette"], ["macro"]),
        ]
    )
    mr0, mc0, mh, _ = bbox_stats(nodes, "macro", "macro")
    nodes.append(onnx.helper.make_node("Div", [mh, nrows], ["tile_size"]))
    mrow, mcol, _ = selection_matrices(nodes, mr0, mc0, nrows, ncols, "macro_sample", stride="tile_size")
    occupancy = extract(nodes, "macro", mrow, mcol, "macro_sample")
    nodes.extend(
        [
            onnx.helper.make_node("Mul", [palette, occupancy], ["masked_palette"]),
            onnx.helper.make_node("Sub", [inside, occupancy], ["empty_cells"]),
            onnx.helper.make_node("Mul", ["empty_cells", "onehot_bg"], ["background"]),
            onnx.helper.make_node("Add", ["masked_palette", "background"], ["output"]),
        ]
    )
    graph = onnx.helper.make_graph(nodes, "task170_palette_macro_crop", [inp], [out], initializers)
    return onnx.helper.make_model(graph, ir_version=U._IR_VERSION, opset_imports=U._OPSET_IMPORTS)


def verify(path: Path, data: dict, task: int) -> tuple[int, int, int, float]:
    if path.stat().st_size > FILESIZE_LIMIT:
        raise RuntimeError(f"model exceeds 1.44 MiB: {path.stat().st_size} bytes")
    original = onnx.load(path)
    onnx.checker.check_model(original)
    sanitized = U.sanitize_model(original)
    if sanitized is None:
        raise RuntimeError("sanitize_model failed")
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(MODEL_DIR / f"profile_task{task:03d}")
    session = ort.InferenceSession(sanitized.SerializeToString(), options)
    r1, w1, _ = U.verify_subset(session, data["train"] + data["test"])
    r2, w2, _ = U.verify_subset(session, data["arc-gen"])
    trace_path = session.end_profiling()
    wrong = int(w1 + w2)
    if wrong:
        raise RuntimeError(f"{wrong} wrong ({r1 + r2} right)")
    memory, scored_params = U.score_network(sanitized, trace_path)
    params = U.calculate_params(onnx.load(path))
    if memory is None or scored_params is None or params is None or int(params) != int(scored_params):
        raise RuntimeError("cost measurement failed")
    points = max(1.0, 25.0 - math.log(max(1.0, float(memory + params))))
    return wrong, int(memory), int(params), float(points)


def build_task(task: int) -> Result:
    rules = {
        216: "crop the solid 1/2 rectangle containing the most color-2 cells and move it to top-left",
        170: "crop the multicolor palette component and mask it by the dominant-color macro-tile occupancy grid",
    }
    data = json.loads((DATA_DIR / f"task{task:03d}.json").read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = Result(task=task, status="unsolved", rule=rules[task], examples=len(examples))
    mismatch = detect(task, examples)
    if mismatch:
        result.reason = mismatch
        return result
    model = model216() if task == 216 else model170()
    model_path = MODEL_DIR / f"task{task:03d}.onnx"
    onnx.save(model, model_path)
    try:
        wrong, memory, params, points = verify(model_path, data, task)
    except Exception as exc:  # noqa: BLE001
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return Result(
        task=task,
        status="solved",
        rule=rules[task],
        examples=len(examples),
        wrong_count=wrong,
        memory=memory,
        params=params,
        estimated_points=points,
        model_path=str(model_path.resolve()),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-ids", type=int, nargs="*", default=[170, 216])
    args = parser.parse_args()
    unsupported = set(args.task_ids) - {170, 216}
    if unsupported:
        parser.error(f"unsupported task ids: {sorted(unsupported)}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results = [build_task(task) for task in args.task_ids]
    (OUT_DIR / "metrics.json").write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    summary = {
        "builder_script": str(Path(__file__).resolve()),
        "model_dir": str(MODEL_DIR.resolve()),
        "tasks_solved": sum(r.status == "solved" for r in results),
        "estimated_points": sum(r.estimated_points or 0.0 for r in results),
        "results": [asdict(r) for r in results],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if all(r.status == "solved" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
