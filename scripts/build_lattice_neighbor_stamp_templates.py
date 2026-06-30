#!/usr/bin/env python3
"""Lattice neighbor-stamp ONNX templates: copy a template cell's neighborhood.

Rule family (task080): the grid is a lattice of content cells separated by
full rows/columns of a line color (pitch p in {3,4,5} pixels). One accent
color A has exactly one "template" cell with nonzero cell-neighbors (at pixel
offsets {-p,0,p} x {-p,0,p}) plus several isolated cells. The template's full
3x3 cell-neighborhood color pattern is stamped around every isolated A cell,
clipped at the grid borders and writing only empty pixels.

ONNX: pitch is read as the difference of the first two fully-nonzero rows;
dynamic shift matrices relu(1 - (D -+ p)^2) with D[r,j] = j - r implement the
eight +-p moves via MatMul (the 8-neighbor probe sum is (A+B+I)@N@(A+B+I)-N);
per-offset neighborhood colors come from flattened 2-D MatMuls of the one-hot
input with the shifted template mask, and the stamp is a single (10,8)x(8,900)
MatMul over the shifted isolated masks whose channel-0 weights are -1 so that
stamped pixels drop out of the background channel without extra tensors (the
harness thresholds the raw output at > 0).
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

# (dr, dc) cell offsets in units of the pitch; order is shared by the
# template-weight Concat and the isolated-mask Concat in the ONNX graph.
OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class LatticeStampResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def shift(mask: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Move mask content by (dr, dc); off-grid content drops, fill with 0."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    rs0, rs1 = max(0, dr), min(h, h + dr)
    cs0, cs1 = max(0, dc), min(w, w + dc)
    out[rs0:rs1, cs0:cs1] = mask[rs0 - dr:rs1 - dr, cs0 - dc:cs1 - dc]
    return out


def predict(grid: np.ndarray) -> np.ndarray | str:
    """Apply the stamp rule; return the predicted grid or a reason string."""
    h, w = grid.shape
    nz = grid != 0
    full_rows = [r for r in range(h) if nz[r].all()]
    full_cols = [c for c in range(w) if nz[:, c].all()]
    if len(full_rows) < 2 or len(full_cols) < 2:
        return "fewer than two full lattice rows/cols"
    line_colors = set()
    for r in full_rows:
        vals = set(grid[r].tolist())
        if len(vals) != 1:
            return "full row is not a uniform lattice line"
        line_colors |= vals
    for c in full_cols:
        vals = set(grid[:, c].tolist())
        if len(vals) != 1:
            return "full col is not a uniform lattice line"
        line_colors |= vals
    if len(line_colors) != 1:
        return "row and column line colors differ"
    line_color = line_colors.pop()
    pitch_r = full_rows[1] - full_rows[0]
    pitch_c = full_cols[1] - full_cols[0]
    if pitch_r != pitch_c:
        return "row pitch differs from column pitch"
    p = pitch_r
    nbr_sum = np.zeros((h, w), dtype=int)
    for dr, dc in OFFSETS:
        nbr_sum += shift(nz.astype(int), dr * p, dc * p)
    empty8 = nbr_sum == 0
    iso_colors = sorted(set(grid[nz & empty8].tolist()))
    if len(iso_colors) != 1:
        return f"isolated colors not unique: {iso_colors}"
    accent = iso_colors[0]
    if accent == line_color:
        return "accent color equals line color"
    iso_mask = (grid == accent) & empty8
    tmpl_mask = (grid == accent) & ~empty8
    if not tmpl_mask.any():
        return "no template cell for the accent color"
    pred = grid.copy()
    for dr, dc in OFFSETS:
        t_o = shift(tmpl_mask, dr * p, dc * p)
        vals = grid[t_o]
        vals = vals[vals != 0]
        colors = sorted(set(vals.tolist()))
        if len(colors) > 1:
            return f"template neighborhood at offset {(dr, dc)} is multi-color"
        if not colors:
            continue
        i_o = shift(iso_mask, dr * p, dc * p)
        targets = i_o & (grid == 0)
        if ((pred != 0) & targets & (pred != colors[0])).any():
            return "stamp conflict between offsets"
        pred[targets] = colors[0]
    return pred


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if isinstance(pred, str):
            return pred
        if not np.array_equal(pred, o):
            return "output is not the neighbor-stamped input"
    return None


def make_lattice_stamp_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    sel0 = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel0[0, 0, 0, 0] = 1.0
    iota = np.arange(HEIGHT, dtype=np.float32)
    dmat = (iota.reshape(1, WIDTH) - iota.reshape(HEIGHT, 1)).reshape(1, 1, HEIGHT, WIDTH)
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(sel0, name="sel0"),
        numpy_helper.from_array(iota.reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(dmat.astype(np.float32), name="dmat"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG_POS, dtype=np.float32), name="big"),
        numpy_helper.from_array(np.asarray([1, CHANNELS, 1, HEIGHT * WIDTH], dtype=np.int64), name="shape_xf"),
        numpy_helper.from_array(np.asarray([HEIGHT * WIDTH, 1], dtype=np.int64), name="shape_col"),
        numpy_helper.from_array(np.asarray([1, HEIGHT * WIDTH], dtype=np.int64), name="shape_row"),
        numpy_helper.from_array(np.asarray([1, CHANNELS, HEIGHT, WIDTH], dtype=np.int64), name="shape_grid"),
    ]
    nodes = [
        # Presence / nonzero / empty masks.
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["xm"]),
        onnx.helper.make_node("ReduceSum", ["xm"], ["nz"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "nz"], ["x0"]),
        # Pitch p = second full-nonzero row index minus the first.
        onnx.helper.make_node("ReduceSum", ["present"], ["row_wid"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["nz"], ["row_cnt"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["row_wid", "row_cnt"], ["row_zc"]),
        onnx.helper.make_node("Mul", ["row_zc", "row_zc"], ["row_zc_sq"]),
        onnx.helper.make_node("Sub", ["one", "row_zc_sq"], ["full_raw"]),
        onnx.helper.make_node("Relu", ["full_raw"], ["full_pos"]),
        onnx.helper.make_node("Clip", ["row_wid"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["full_pos", "row_any"], ["full_row"]),
        onnx.helper.make_node("Sub", ["one", "full_row"], ["not_full"]),
        onnx.helper.make_node("Mul", ["not_full", "big"], ["full_pen"]),
        onnx.helper.make_node("Mul", ["full_row", "iota_r"], ["full_pos_idx"]),
        onnx.helper.make_node("Add", ["full_pos_idx", "full_pen"], ["row_masked"]),
        onnx.helper.make_node("ReduceMin", ["row_masked"], ["r1"], keepdims=1),
        onnx.helper.make_node("Sub", ["iota_r", "r1"], ["r1_d"]),
        onnx.helper.make_node("Mul", ["r1_d", "r1_d"], ["r1_dsq"]),
        onnx.helper.make_node("Sub", ["one", "r1_dsq"], ["r1_oh_raw"]),
        onnx.helper.make_node("Relu", ["r1_oh_raw"], ["r1_oh"]),
        onnx.helper.make_node("Mul", ["r1_oh", "big"], ["r1_pen"]),
        onnx.helper.make_node("Add", ["row_masked", "r1_pen"], ["row_masked2"]),
        onnx.helper.make_node("ReduceMin", ["row_masked2"], ["r2"], keepdims=1),
        onnx.helper.make_node("Sub", ["r2", "r1"], ["pitch"]),
        # Shift matrices: amat[r,j]=1 iff j=r+p, bmat[r,j]=1 iff j=r-p.
        # MatMul(amat,X): Y[r]=X[r+p]; MatMul(bmat,X): Y[r]=X[r-p];
        # MatMul(X,amat): Y[:,c]=X[:,c-p]; MatMul(X,bmat): Y[:,c]=X[:,c+p].
        onnx.helper.make_node("Sub", ["dmat", "pitch"], ["da"]),
        onnx.helper.make_node("Mul", ["da", "da"], ["da_sq"]),
        onnx.helper.make_node("Sub", ["one", "da_sq"], ["amat_raw"]),
        onnx.helper.make_node("Relu", ["amat_raw"], ["amat"]),
        onnx.helper.make_node("Add", ["dmat", "pitch"], ["db"]),
        onnx.helper.make_node("Mul", ["db", "db"], ["db_sq"]),
        onnx.helper.make_node("Sub", ["one", "db_sq"], ["bmat_raw"]),
        onnx.helper.make_node("Relu", ["bmat_raw"], ["bmat"]),
        # Probe the 8 cell-neighbors of every pixel: nbr_sum(r,c) = sum of
        # nz(r+dr*p, c+dc*p); off-grid probes read zero-fill.
        onnx.helper.make_node("MatMul", ["amat", "nz"], ["n_d"]),
        onnx.helper.make_node("MatMul", ["bmat", "nz"], ["n_u"]),
        onnx.helper.make_node("MatMul", ["nz", "bmat"], ["n_r"]),
        onnx.helper.make_node("MatMul", ["nz", "amat"], ["n_l"]),
        onnx.helper.make_node("MatMul", ["n_d", "bmat"], ["n_dr"]),
        onnx.helper.make_node("MatMul", ["n_d", "amat"], ["n_dl"]),
        onnx.helper.make_node("MatMul", ["n_u", "bmat"], ["n_ur"]),
        onnx.helper.make_node("MatMul", ["n_u", "amat"], ["n_ul"]),
        onnx.helper.make_node("Add", ["n_d", "n_u"], ["ns_a"]),
        onnx.helper.make_node("Add", ["n_r", "n_l"], ["ns_b"]),
        onnx.helper.make_node("Add", ["n_dr", "n_dl"], ["ns_c"]),
        onnx.helper.make_node("Add", ["n_ur", "n_ul"], ["ns_d"]),
        onnx.helper.make_node("Add", ["ns_a", "ns_b"], ["ns_ab"]),
        onnx.helper.make_node("Add", ["ns_c", "ns_d"], ["ns_cd"]),
        onnx.helper.make_node("Add", ["ns_ab", "ns_cd"], ["nbr_sum"]),
        onnx.helper.make_node("Sub", ["one", "nbr_sum"], ["empty8_raw"]),
        onnx.helper.make_node("Relu", ["empty8_raw"], ["empty8"]),
        # Accent channel = the unique channel with isolated nonzero pixels.
        onnx.helper.make_node("Mul", ["xm", "empty8"], ["iso_ch"]),
        onnx.helper.make_node("ReduceSum", ["iso_ch"], ["iso_cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["iso_cnt"], ["a_hot"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["xm", "a_hot"], ["a_ch"]),
        onnx.helper.make_node("ReduceSum", ["a_ch"], ["a_sp"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["iso_ch"], ["iso"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["a_sp", "iso"], ["tmpl"]),
        # Move tmpl and iso by each of the 8 offsets (move down = bmat@X,
        # move right = X@amat).
        onnx.helper.make_node("MatMul", ["bmat", "tmpl"], ["t_d"]),
        onnx.helper.make_node("MatMul", ["amat", "tmpl"], ["t_u"]),
        onnx.helper.make_node("MatMul", ["tmpl", "amat"], ["t_r"]),
        onnx.helper.make_node("MatMul", ["tmpl", "bmat"], ["t_l"]),
        onnx.helper.make_node("MatMul", ["t_d", "amat"], ["t_dr"]),
        onnx.helper.make_node("MatMul", ["t_d", "bmat"], ["t_dl"]),
        onnx.helper.make_node("MatMul", ["t_u", "amat"], ["t_ur"]),
        onnx.helper.make_node("MatMul", ["t_u", "bmat"], ["t_ul"]),
        onnx.helper.make_node("MatMul", ["bmat", "iso"], ["i_d"]),
        onnx.helper.make_node("MatMul", ["amat", "iso"], ["i_u"]),
        onnx.helper.make_node("MatMul", ["iso", "amat"], ["i_r"]),
        onnx.helper.make_node("MatMul", ["iso", "bmat"], ["i_l"]),
        onnx.helper.make_node("MatMul", ["i_d", "amat"], ["i_dr"]),
        onnx.helper.make_node("MatMul", ["i_d", "bmat"], ["i_dl"]),
        onnx.helper.make_node("MatMul", ["i_u", "amat"], ["i_ur"]),
        onnx.helper.make_node("MatMul", ["i_u", "bmat"], ["i_ul"]),
        # Per-offset neighborhood colors: w_o[v] = 1 iff the moved template
        # overlaps color v (flattened MatMul keeps intermediates small).
        onnx.helper.make_node("Reshape", ["xm", "shape_xf"], ["xf"]),
    ]
    # OFFSETS order: (-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)
    moved = {
        (-1, -1): "ul", (-1, 0): "u", (-1, 1): "ur",
        (0, -1): "l", (0, 1): "r",
        (1, -1): "dl", (1, 0): "d", (1, 1): "dr",
    }
    w_names, i_names = [], []
    for dr, dc in OFFSETS:
        tag = moved[(dr, dc)]
        nodes.extend([
            onnx.helper.make_node("Reshape", [f"t_{tag}", "shape_col"], [f"tf_{tag}"]),
            onnx.helper.make_node("MatMul", ["xf", f"tf_{tag}"], [f"w_raw_{tag}"]),
            onnx.helper.make_node("Clip", [f"w_raw_{tag}"], [f"w_{tag}"], min=0.0, max=1.0),
            onnx.helper.make_node("Reshape", [f"i_{tag}", "shape_row"], [f"if_{tag}"]),
        ])
        w_names.append(f"w_{tag}")
        i_names.append(f"if_{tag}")
    nodes.extend([
        # stamp[v, x] = sum_o w_o[v] * iso_moved_o(x), via one MatMul.
        onnx.helper.make_node("Concat", w_names, ["w_all"], axis=3),
        onnx.helper.make_node("Concat", i_names, ["iso_all"], axis=0),
        onnx.helper.make_node("MatMul", ["w_all", "iso_all"], ["stamp_f"]),
        onnx.helper.make_node("Reshape", ["stamp_f", "shape_grid"], ["stamp"]),
        # Write only empty active pixels; flip their channel 0 off.
        onnx.helper.make_node("Mul", ["stamp", "x0"], ["stamp_emp"]),
        onnx.helper.make_node("ReduceSum", ["stamp_emp"], ["any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["any_raw"], ["stamp_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["stamp_any", "sel0"], ["ch0_sub"]),
        onnx.helper.make_node("Add", ["input", "stamp_emp"], ["with_stamp"]),
        onnx.helper.make_node("Sub", ["with_stamp", "ch0_sub"], ["output"]),
    ])
    graph = onnx.helper.make_graph(nodes, "lattice_neighbor_stamp", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> LatticeStampResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = LatticeStampResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_lattice_stamp_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return LatticeStampResult(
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
    run_dir = args.work_dir / f"lattice_neighbor_stamp_{timestamp}"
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
