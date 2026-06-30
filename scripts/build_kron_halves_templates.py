#!/usr/bin/env python3
"""Dynamic Kronecker-halves ONNX templates (task275).

Rule family: the input is two HxH halves along its longer axis (H = 3 or 4
in the data, handled fully dynamically): one half is an 8-stencil, the
other a sparse color grid. Output (H^2 x H^2) = kron(colors, stencil != 0):
block (i,j) is the stencil mask recolored to color(i,j). H, the split
orientation, and which half is the stencil are all computed inside the
graph (int64 Div/Mod build the dynamic upsample/tile gather matrices).
CROP task with an output extent different from the input: every channel is
masked to zero outside the H^2 x H^2 extent, with channel 0 set on
empty-output cells inside it.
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
from onnx import TensorProto, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402


CHANNELS = 10
HEIGHT = 30
WIDTH = 30
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)
STENCIL_COLOR = 8


@dataclass
class KronHalvesResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray | None:
    height, width = grid.shape
    if width == 2 * height:
        size = height
        half_a, half_b = grid[:, :size], grid[:, size:]
    elif height == 2 * width:
        size = width
        half_a, half_b = grid[:size], grid[size:]
    else:
        return None
    if size * size > HEIGHT:
        return None
    a8, b8 = (half_a == STENCIL_COLOR).any(), (half_b == STENCIL_COLOR).any()
    if a8 == b8:
        return None
    stencil, colors = (half_a, half_b) if a8 else (half_b, half_a)
    if not set(np.unique(stencil)) <= {0, STENCIL_COLOR}:
        return None
    if STENCIL_COLOR in colors:
        return None
    if out_shape != (size * size, size * size):
        return None
    return np.kron(colors, (stencil == STENCIL_COLOR).astype(grid.dtype))


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = predict(i, o.shape)
        if pred is None:
            return "not a stencil/colors Kronecker-halves instance"
        if not np.array_equal(pred, o):
            return "output is not kron(colors, stencil)"
    return None


def make_kron_halves_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    iota_r = np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1)
    iota_c = np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH)
    sel_sten = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_sten[0, STENCIL_COLOR, 0, 0] = 1.0
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(iota_r, name="iota_r"),
        numpy_helper.from_array(iota_c, name="iota_c"),
        numpy_helper.from_array(iota_c - iota_r, name="ci_diff"),
        numpy_helper.from_array(iota_r - iota_c, name="ic_diff"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.int64).reshape(1, 1, HEIGHT, 1), name="iota_r_i64"),
        numpy_helper.from_array(sel_sten, name="sel_sten"),
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        # Active extents -> block size hb and split orientation.
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["row_cnt"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_cnt"], ["row_has"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_has"], ["h_in"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_cnt"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_cnt"], ["col_has"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_has"], ["w_in"], axes=[3], keepdims=1),
        # hflag = 1 iff w_in == 2 * h_in (horizontal split).
        onnx.helper.make_node("Add", ["h_in", "h_in"], ["h2x"]),
        onnx.helper.make_node("Sub", ["w_in", "h2x"], ["hf_d"]),
        onnx.helper.make_node("Mul", ["hf_d", "hf_d"], ["hf_dsq"]),
        onnx.helper.make_node("Sub", ["one", "hf_dsq"], ["hf_raw"]),
        onnx.helper.make_node("Relu", ["hf_raw"], ["hflag"]),
        onnx.helper.make_node("Sub", ["one", "hflag"], ["vflag"]),
        onnx.helper.make_node("Mul", ["hflag", "h_in"], ["hb_h"]),
        onnx.helper.make_node("Mul", ["vflag", "w_in"], ["hb_v"]),
        onnx.helper.make_node("Add", ["hb_h", "hb_v"], ["hb"]),
        # Extract the two halves to the top-left hb x hb corner.
        onnx.helper.make_node("Sub", ["hb", "iota_r"], ["tl_r_raw"]),
        onnx.helper.make_node("Clip", ["tl_r_raw"], ["tl_r"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["hb", "iota_c"], ["tl_c_raw"]),
        onnx.helper.make_node("Clip", ["tl_c_raw"], ["tl_c"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["tl_r", "tl_c"], ["tl_mask"]),
        onnx.helper.make_node("Mul", ["input", "tl_mask"], ["half_a"]),
        # Shift matrices: rows up by hb (p_rows) / cols left by hb (q_cols).
        onnx.helper.make_node("Sub", ["ci_diff", "hb"], ["pr_d"]),
        onnx.helper.make_node("Mul", ["pr_d", "pr_d"], ["pr_dsq"]),
        onnx.helper.make_node("Sub", ["one", "pr_dsq"], ["pr_raw"]),
        onnx.helper.make_node("Relu", ["pr_raw"], ["p_rows"]),
        onnx.helper.make_node("Sub", ["ic_diff", "hb"], ["qc_d"]),
        onnx.helper.make_node("Mul", ["qc_d", "qc_d"], ["qc_dsq"]),
        onnx.helper.make_node("Sub", ["one", "qc_dsq"], ["qc_raw"]),
        onnx.helper.make_node("Relu", ["qc_raw"], ["q_cols"]),
        onnx.helper.make_node("MatMul", ["input", "q_cols"], ["b_horiz"]),
        onnx.helper.make_node("MatMul", ["p_rows", "input"], ["b_vert"]),
        onnx.helper.make_node("Mul", ["b_horiz", "hflag"], ["b_h_sel"]),
        onnx.helper.make_node("Mul", ["b_vert", "vflag"], ["b_v_sel"]),
        onnx.helper.make_node("Add", ["b_h_sel", "b_v_sel"], ["half_b_raw"]),
        onnx.helper.make_node("Mul", ["half_b_raw", "tl_mask"], ["half_b"]),
        # Which half is the 8-stencil.
        onnx.helper.make_node("Mul", ["half_a", "sel_sten"], ["a8_marked"]),
        onnx.helper.make_node("ReduceSum", ["a8_marked"], ["a8_cnt"], keepdims=1),
        onnx.helper.make_node("Clip", ["a8_cnt"], ["aflag"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "aflag"], ["bflag"]),
        onnx.helper.make_node("Mul", ["half_a", "aflag"], ["sten_a"]),
        onnx.helper.make_node("Mul", ["half_b", "bflag"], ["sten_b"]),
        onnx.helper.make_node("Add", ["sten_a", "sten_b"], ["sten_half"]),
        onnx.helper.make_node("Mul", ["half_a", "bflag"], ["colr_a"]),
        onnx.helper.make_node("Mul", ["half_b", "aflag"], ["colr_b"]),
        onnx.helper.make_node("Add", ["colr_a", "colr_b"], ["colr"]),
        onnx.helper.make_node("Mul", ["sten_half", "sel_sten"], ["sten_marked"]),
        onnx.helper.make_node("ReduceSum", ["sten_marked"], ["sten"], axes=[1], keepdims=1),
        # Gather matrices: u[I,i] = [i == I // hb], t[I,a] = [a == I % hb].
        onnx.helper.make_node("Cast", ["hb"], ["hb_i64"], to=TensorProto.INT64),
        onnx.helper.make_node("Div", ["iota_r_i64", "hb_i64"], ["quot_i64"]),
        onnx.helper.make_node("Cast", ["quot_i64"], ["quot"], to=TensorProto.FLOAT),
        onnx.helper.make_node("Mod", ["iota_r_i64", "hb_i64"], ["rem_i64"]),
        onnx.helper.make_node("Cast", ["rem_i64"], ["rem"], to=TensorProto.FLOAT),
        onnx.helper.make_node("Sub", ["iota_c", "quot"], ["u_d"]),
        onnx.helper.make_node("Mul", ["u_d", "u_d"], ["u_dsq"]),
        onnx.helper.make_node("Sub", ["one", "u_dsq"], ["u_raw"]),
        onnx.helper.make_node("Relu", ["u_raw"], ["u_mat"]),
        onnx.helper.make_node("Sub", ["iota_c", "rem"], ["t_d"]),
        onnx.helper.make_node("Mul", ["t_d", "t_d"], ["t_dsq"]),
        onnx.helper.make_node("Sub", ["one", "t_dsq"], ["t_raw"]),
        onnx.helper.make_node("Relu", ["t_raw"], ["t_mat"]),
        onnx.helper.make_node("Transpose", ["u_mat"], ["u_mat_t"], perm=[0, 1, 3, 2]),
        onnx.helper.make_node("Transpose", ["t_mat"], ["t_mat_t"], perm=[0, 1, 3, 2]),
        # Upsampled colors and tiled stencil -> Kronecker product.
        onnx.helper.make_node("MatMul", ["u_mat", "colr"], ["up_rows"]),
        onnx.helper.make_node("MatMul", ["up_rows", "u_mat_t"], ["up"]),
        onnx.helper.make_node("MatMul", ["t_mat", "sten"], ["tile_rows"]),
        onnx.helper.make_node("MatMul", ["tile_rows", "t_mat_t"], ["tile"]),
        onnx.helper.make_node("Mul", ["up", "tile"], ["kron_all"]),
        onnx.helper.make_node("Mul", ["kron_all", "chan_mask"], ["fg_raw"]),
        # Output extent hb^2 x hb^2 and the background channel inside it.
        onnx.helper.make_node("Mul", ["hb", "hb"], ["hb_sq"]),
        onnx.helper.make_node("Sub", ["hb_sq", "iota_r"], ["ex_r_raw"]),
        onnx.helper.make_node("Clip", ["ex_r_raw"], ["ex_r"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["hb_sq", "iota_c"], ["ex_c_raw"]),
        onnx.helper.make_node("Clip", ["ex_c_raw"], ["ex_c"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["ex_r", "ex_c"], ["ex_mask"]),
        onnx.helper.make_node("Mul", ["fg_raw", "ex_mask"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["ex_mask", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_chan"]),
        onnx.helper.make_node("Add", ["fg", "bg_chan"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "kron_halves", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> KronHalvesResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = KronHalvesResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_kron_halves_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return KronHalvesResult(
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
    run_dir = args.work_dir / f"kron_halves_{timestamp}"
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
