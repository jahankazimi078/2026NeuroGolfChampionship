#!/usr/bin/env python3
"""Build template-based NeuroGolf ONNX submissions."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime


ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402


CHANNELS = 10
HEIGHT = 30
WIDTH = 30


@dataclass
class TemplateResult:
    task: int
    template: str
    examples: int
    memory: int
    params: int
    estimated_points: float
    model_path: str


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def kron_nonzero_input(grid: list[list[int]]) -> list[list[int]]:
    h, w = len(grid), len(grid[0])
    out = []
    for block_r in range(h):
        for r in range(h):
            row = []
            for block_c in range(w):
                row.extend(grid[r] if grid[block_r][block_c] != 0 else [0] * w)
            out.append(row)
    return out


def matches_kron_nonzero_input(data: dict) -> tuple[bool, tuple[int, int] | None]:
    examples = data["train"] + data["test"] + data["arc-gen"]
    dims = set()
    for example in examples:
        grid = example["input"]
        if not grid or not grid[0]:
            return False, None
        h, w = len(grid), len(grid[0])
        if h * h > HEIGHT or w * w > WIDTH:
            return False, None
        dims.add((h, w))
        if example["output"] != kron_nonzero_input(grid):
            return False, None
    if len(dims) != 1:
        return False, None
    return True, next(iter(dims))


def int64_tensor(name: str, values: list[int]) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, onnx.TensorProto.INT64, [len(values)], values)


def make_kron_nonzero_input_model(h: int, w: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    initializers = [
        onnx.helper.make_tensor("mask_W", ng._DATA_TYPE, [1, CHANNELS, 1, 1], [0.0] + [1.0] * 9),
        onnx.helper.make_tensor("area_W", ng._DATA_TYPE, [1, CHANNELS, 1, 1], [1.0] * CHANNELS),
        onnx.helper.make_tensor("expand_W", ng._DATA_TYPE, [1, 1, h, w], [1.0] * (h * w)),
        onnx.helper.make_tensor("zero_channel_W", ng._DATA_TYPE, [CHANNELS, 1, 1, 1], [1.0] + [0.0] * 9),
        int64_tensor("starts", [0, 0, 0, 0]),
        int64_tensor("ends", [1, CHANNELS, HEIGHT, WIDTH]),
        int64_tensor("mask_ends", [1, 1, HEIGHT, WIDTH]),
        int64_tensor("axes", [0, 1, 2, 3]),
    ]

    tile_kernel_h = h * (h - 1) + 1
    tile_kernel_w = w * (w - 1) + 1
    tile_weights = np.zeros((CHANNELS, 1, tile_kernel_h, tile_kernel_w), dtype=np.float32)
    for channel in range(CHANNELS):
        for block_r in range(h):
            for block_c in range(w):
                tile_weights[channel, 0, block_r * h, block_c * w] = 1.0
    initializers.append(
        onnx.helper.make_tensor("tile_W", ng._DATA_TYPE, list(tile_weights.shape), tile_weights.ravel().tolist())
    )

    nodes = [
        onnx.helper.make_node("Conv", ["input", "mask_W"], ["nonzero_mask"]),
        onnx.helper.make_node("Conv", ["input", "area_W"], ["area_mask"]),
        onnx.helper.make_node(
            "ConvTranspose",
            ["nonzero_mask", "expand_W"],
            ["expanded_mask_raw"],
            strides=[h, w],
            kernel_shape=[h, w],
        ),
        onnx.helper.make_node("Slice", ["expanded_mask_raw", "starts", "mask_ends", "axes"], ["expanded_mask"]),
        onnx.helper.make_node(
            "ConvTranspose",
            ["area_mask", "expand_W"],
            ["expanded_area_raw"],
            strides=[h, w],
            kernel_shape=[h, w],
        ),
        onnx.helper.make_node("Slice", ["expanded_area_raw", "starts", "mask_ends", "axes"], ["expanded_area"]),
        onnx.helper.make_node(
            "ConvTranspose",
            ["input", "tile_W"],
            ["tiled_input_raw"],
            group=CHANNELS,
            kernel_shape=[tile_kernel_h, tile_kernel_w],
        ),
        onnx.helper.make_node("Slice", ["tiled_input_raw", "starts", "ends", "axes"], ["tiled_input"]),
        onnx.helper.make_node("Mul", ["tiled_input", "expanded_mask"], ["foreground"]),
        onnx.helper.make_node("Sub", ["expanded_area", "expanded_mask"], ["zero_block_mask"]),
        onnx.helper.make_node("Conv", ["zero_block_mask", "zero_channel_W"], ["zero_background"]),
        onnx.helper.make_node("Add", ["foreground", "zero_background"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "kron_nonzero_input", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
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


def create_submission_zip(model_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for model_path in sorted(model_dir.glob("task*.onnx")):
            zf.write(model_path, model_path.name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--submissions-dir", type=Path, default=ROOT / "submissions")
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"template_submission_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    args.submissions_dir.mkdir(parents=True, exist_ok=True)

    results: list[TemplateResult] = []
    skipped = []
    for task_path in sorted(args.data_dir.glob("task*.json")):
        task_num = int(task_path.stem.removeprefix("task"))
        data = load_task(task_path)
        examples = data["train"] + data["test"] + data["arc-gen"]
        matched, dims = matches_kron_nonzero_input(data)
        if not matched or dims is None:
            skipped.append(task_num)
            continue
        model = make_kron_nonzero_input_model(*dims)
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(model, model_path)
        memory, params, points = verify_model(model_path, examples, task_num)
        result = TemplateResult(
            task=task_num,
            template=f"kron_nonzero_input_{dims[0]}x{dims[1]}",
            examples=len(examples),
            memory=memory,
            params=params,
            estimated_points=points,
            model_path=str(model_path),
        )
        results.append(result)
        print(
            f"task{task_num:03d} solved with {result.template}: "
            f"memory={memory} params={params} est_points={points:.3f}",
            flush=True,
        )

    if not results:
        raise SystemExit("No template-matched tasks were solved.")

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(result) for result in results], indent=2) + "\n")
    csv_path = args.submissions_dir / f"submission_{timestamp}.csv"
    csv_path.write_text("task,template,memory,params,estimated_points,model_path\n" + "\n".join(
        f"task{r.task:03d},{r.template},{r.memory},{r.params},{r.estimated_points:.6f},{r.model_path}"
        for r in results
    ) + "\n")
    zip_path = args.submissions_dir / f"submission_{timestamp}.zip"
    create_submission_zip(model_dir, zip_path)
    summary = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "metrics_path": str(metrics_path),
        "csv_path": str(csv_path),
        "zip_path": str(zip_path),
        "tasks_solved": len(results),
        "estimated_points": sum(result.estimated_points for result in results),
        "skipped_tasks": len(skipped),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
