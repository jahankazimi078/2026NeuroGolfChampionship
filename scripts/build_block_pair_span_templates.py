#!/usr/bin/env python3
"""Block-pair-span ONNX templates: same-color blocks connect across the lattice.

Rule family (task009): the grid is a lattice of uniform 2x2 blocks separated
by full one-cell lines of a (variable) separator color every 3 cells. Within
the block grid, any two same-colored blocks sharing a block row or block
column are connected by filling every block between them with that color;
everything else is unchanged. The graph downsamples to block space with a
stride-3 group convolution, computes per-line min/max spans per channel with
masked reductions, and upsamples back with constant block-to-cell matrices.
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
NB = 10  # block-space extent for a 30-cell axis with period 3


@dataclass
class BlockPairSpanResult:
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
    if H % 3 != 2 or W % 3 != 2:
        return None
    sepc = grid[2, 0] if H > 2 else None
    if sepc is None or sepc == 0:
        return None
    if not all(np.all(grid[r] == sepc) for r in range(2, H, 3)):
        return None
    if not all(np.all(grid[:, c] == sepc) for c in range(2, W, 3)):
        return None
    nbr, nbc = (H + 1) // 3, (W + 1) // 3
    bm = grid[0::3, 0::3]
    for br in range(nbr):
        for bc in range(nbc):
            if not np.all(grid[3 * br : 3 * br + 2, 3 * bc : 3 * bc + 2] == bm[br, bc]):
                return None
    fill = bm.copy()
    for c in sorted(set(bm.ravel()) - {0}):
        mask = bm == c
        for br in range(nbr):
            cs = np.where(mask[br])[0]
            if len(cs) >= 2:
                seg = fill[br, cs.min() : cs.max() + 1]
                if np.any((seg != 0) & (seg != c)):
                    return None
                fill[br, cs.min() : cs.max() + 1] = c
        for bc in range(nbc):
            rs = np.where(mask[:, bc])[0]
            if len(rs) >= 2:
                seg = fill[rs.min() : rs.max() + 1, bc]
                if np.any((seg != 0) & (seg != c)):
                    return None
                fill[rs.min() : rs.max() + 1, bc] = c
    pred = grid.copy()
    for br in range(nbr):
        for bc in range(nbc):
            pred[3 * br : 3 * br + 2, 3 * bc : 3 * bc + 2] = fill[br, bc]
    return pred


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not a uniform 2x2-block lattice instance"
        if not np.array_equal(pred, o):
            return "output is not the per-line block span fill"
    return None


def make_block_pair_span_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    up_r = np.zeros((1, 1, HEIGHT, NB), dtype=np.float32)
    up_c = np.zeros((1, 1, NB, WIDTH), dtype=np.float32)
    sep_r = np.zeros((1, 1, HEIGHT, 1), dtype=np.float32)
    sep_c = np.zeros((1, 1, 1, WIDTH), dtype=np.float32)
    for r in range(HEIGHT):
        if r % 3 == 2:
            sep_r[0, 0, r, 0] = 1.0
        else:
            up_r[0, 0, r, r // 3] = 1.0
    for c in range(WIDTH):
        if c % 3 == 2:
            sep_c[0, 0, 0, c] = 1.0
        else:
            up_c[0, 0, c // 3, c] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.ones((CHANNELS, 1, 1, 1), dtype=np.float32), name="down_w"),
        numpy_helper.from_array(up_r, name="up_r"),
        numpy_helper.from_array(up_c, name="up_c"),
        numpy_helper.from_array(sep_r, name="sep_r"),
        numpy_helper.from_array(sep_c, name="sep_c"),
        numpy_helper.from_array(np.arange(NB, dtype=np.float32).reshape(1, 1, NB, 1), name="iota_br"),
        numpy_helper.from_array(np.arange(NB, dtype=np.float32).reshape(1, 1, 1, NB), name="iota_bc"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]

    def span_nodes(prefix: str, axis: int, iota: str) -> tuple[list, str]:
        """Per-line span fill along `axis` (3: block rows, 2: block cols)."""
        nodes = [
            onnx.helper.make_node("ReduceSum", ["bm"], [f"{prefix}_cnt"], axes=[axis], keepdims=1),
            onnx.helper.make_node("Sub", [f"{prefix}_cnt", "one"], [f"{prefix}_cnt_m1"]),
            onnx.helper.make_node("Clip", [f"{prefix}_cnt_m1"], [f"{prefix}_flag"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", ["bm", iota], [f"{prefix}_pos"]),
            onnx.helper.make_node("Sub", ["one", "bm"], [f"{prefix}_inv"]),
            onnx.helper.make_node("Mul", [f"{prefix}_inv", "big"], [f"{prefix}_invb"]),
            onnx.helper.make_node("Add", [f"{prefix}_pos", f"{prefix}_invb"], [f"{prefix}_posb"]),
            onnx.helper.make_node("ReduceMin", [f"{prefix}_posb"], [f"{prefix}_min"], axes=[axis], keepdims=1),
            onnx.helper.make_node("ReduceMax", [f"{prefix}_pos"], [f"{prefix}_max"], axes=[axis], keepdims=1),
            onnx.helper.make_node("Sub", [iota, f"{prefix}_min"], [f"{prefix}_ge_d"]),
            onnx.helper.make_node("Add", [f"{prefix}_ge_d", "one"], [f"{prefix}_ge_raw"]),
            onnx.helper.make_node("Clip", [f"{prefix}_ge_raw"], [f"{prefix}_ge"], min=0.0, max=1.0),
            onnx.helper.make_node("Sub", [f"{prefix}_max", iota], [f"{prefix}_le_d"]),
            onnx.helper.make_node("Add", [f"{prefix}_le_d", "one"], [f"{prefix}_le_raw"]),
            onnx.helper.make_node("Clip", [f"{prefix}_le_raw"], [f"{prefix}_le"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"{prefix}_ge", f"{prefix}_le"], [f"{prefix}_band"]),
            onnx.helper.make_node("Mul", [f"{prefix}_band", f"{prefix}_flag"], [f"{prefix}_span"]),
        ]
        return nodes, f"{prefix}_span"

    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Block-space color map: sample each block's top-left cell.
        onnx.helper.make_node("Conv", ["marked", "down_w"], ["bm"], group=CHANNELS, strides=[3, 3]),
    ]
    r_nodes, r_span = span_nodes("rw", axis=3, iota="iota_bc")
    c_nodes, c_span = span_nodes("cl", axis=2, iota="iota_br")
    nodes += r_nodes + c_nodes
    nodes += [
        onnx.helper.make_node("Max", ["bm", r_span, c_span], ["fills_b"]),
        # Upsample block space back to 2x2 cells (separator lines excluded).
        onnx.helper.make_node("MatMul", ["up_r", "fills_b"], ["cells_half"]),
        onnx.helper.make_node("MatMul", ["cells_half", "up_c"], ["cells"]),
        onnx.helper.make_node("Mul", ["cells", "present"], ["fg_fill"]),
        # Separator cells keep their input colors.
        onnx.helper.make_node("Add", ["sep_r", "sep_c"], ["sep_sum"]),
        onnx.helper.make_node("Clip", ["sep_sum"], ["sep_flat"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["input", "sep_flat"], ["fg_sep"]),
        onnx.helper.make_node("Add", ["fg_fill", "fg_sep"], ["fg_raw"]),
        onnx.helper.make_node("Mul", ["fg_raw", "present"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "block_pair_span", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> BlockPairSpanResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = BlockPairSpanResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_block_pair_span_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return BlockPairSpanResult(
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
    run_dir = args.work_dir / f"block_pair_span_{timestamp}"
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
