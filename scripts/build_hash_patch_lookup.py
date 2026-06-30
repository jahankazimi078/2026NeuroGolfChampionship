#!/usr/bin/env python3
"""Hash-table patch-lookup ONNX models for same-shape NeuroGolf tasks.

Replaces the per-pattern Conv detector bank of build_patch_lookup.py with a
perfect-hash table: ArgMax color grid -> integer Conv hash -> Mod -> Gather.
Only patches whose output differs from their center color are stored; every
other (including unseen) patch falls back to the identity color, which both
shrinks the model by orders of magnitude and generalizes to hidden examples.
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
FLOAT_EXACT_LIMIT = 2 ** 24  # float32 conv sums must stay exactly representable


@dataclass
class HashLookupResult:
    task: int
    status: str
    kernel_size: int | None = None
    examples: int = 0
    patterns: int = 0
    stored: int = 0
    table_size: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0])


def is_same_shape_task(data: dict) -> bool:
    examples = data["train"] + data["test"] + data["arc-gen"]
    return all(shape(example["input"]) == shape(example["output"]) for example in examples)


def examples_to_arrays(examples: list[dict]) -> tuple[np.ndarray, np.ndarray] | None:
    xs, ys = [], []
    for example in examples:
        converted = ng.convert_to_numpy(example)
        if converted is None:
            return None
        xs.append(converted["input"][0])
        ys.append(converted["output"][0])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def learn_patch_map(
    inputs: np.ndarray,
    outputs: np.ndarray,
    kernel_size: int,
) -> tuple[dict[bytes, int], dict[bytes, int], str | None]:
    """Learn window-key -> output color over active output cells.

    Cells are encoded as 0 for padded/out-of-grid and color+1 for real cells,
    which is exactly what the ONNX graph (ArgMax + presence sum) computes.
    Returns (stored mapping, identity mapping) keyed by window bytes.
    """
    pad = kernel_size // 2
    stored: dict[bytes, int] = {}
    identity: dict[bytes, int] = {}
    for input_grid, output_grid in zip(inputs, outputs, strict=True):
        present = input_grid.sum(axis=0)
        dprime = (input_grid.argmax(axis=0) + 1.0) * present
        dprime = dprime.astype(np.uint8)
        out_active = output_grid.sum(axis=0) > 0
        out_color = output_grid.argmax(axis=0)
        padded = np.zeros((HEIGHT + 2 * pad, WIDTH + 2 * pad), dtype=np.uint8)
        padded[pad : pad + HEIGHT, pad : pad + WIDTH] = dprime
        windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
        windows = windows.reshape(HEIGHT, WIDTH, kernel_size * kernel_size)
        for row, col in zip(*np.nonzero(out_active)):
            key = windows[row, col].tobytes()
            value = int(out_color[row, col])
            center = int(dprime[row, col]) - 1
            if center < 0:
                return {}, {}, "active output over padded input cell"
            target = stored if value != center else identity
            other = identity if value != center else stored
            if key in other:
                return {}, {}, "same patch maps to conflicting outputs"
            previous = target.get(key)
            if previous is not None and previous != value:
                return {}, {}, "same patch maps to conflicting outputs"
            target[key] = value
    return stored, identity, None


def cuckoo_place(slots1: np.ndarray, slots2: np.ndarray, m1: int, m2: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Cuckoo-hash all keys into two tables; returns occupant index arrays or None."""
    t1 = np.full(m1, -1, dtype=np.int64)
    t2 = np.full(m2, -1, dtype=np.int64)
    for start in range(len(slots1)):
        key, table = start, 1
        for _ in range(600):
            if table == 1:
                slot = slots1[key]
                evicted = t1[slot]
                t1[slot] = key
                table = 2
            else:
                slot = slots2[key]
                evicted = t2[slot]
                t2[slot] = key
                table = 1
            if evicted < 0:
                break
            key = evicted
        else:
            return None
    return t1, t2


def find_hash(
    stored: dict[bytes, int],
    identity: dict[bytes, int],
    kernel_size: int,
    rng: np.random.Generator,
) -> dict | None:
    """Search for conv hash weights and cuckoo tables covering all stored patterns."""
    k2 = kernel_size * kernel_size
    weight_limit = (FLOAT_EXACT_LIMIT - 1) // (10 * k2)
    stored_keys = np.frombuffer(b"".join(stored.keys()), dtype=np.uint8).reshape(-1, k2).astype(np.int64)
    stored_colors = np.fromiter(stored.values(), dtype=np.int64, count=len(stored))
    identity_keys = np.frombuffer(b"".join(identity.keys()), dtype=np.uint8).reshape(-1, k2).astype(np.int64)
    n_stored = len(stored)
    m = max(64, int(1.3 * n_stored) | 1)
    for _ in range(6):
        for _ in range(10):
            w1 = rng.integers(1, weight_limit, size=k2, dtype=np.int64)
            w2 = rng.integers(1, weight_limit, size=k2, dtype=np.int64)
            w3 = rng.integers(1, weight_limit, size=k2, dtype=np.int64)
            slots1 = (stored_keys @ w1) % m
            slots2 = (stored_keys @ w2) % m
            checks = stored_keys @ w3
            placed = cuckoo_place(slots1, slots2, m, m)
            if placed is None:
                continue
            t1, t2 = placed
            color1 = np.zeros(m, dtype=np.int64)
            check1 = np.full(m, -1, dtype=np.int64)
            color2 = np.zeros(m, dtype=np.int64)
            check2 = np.full(m, -1, dtype=np.int64)
            occ1, occ2 = t1 >= 0, t2 >= 0
            color1[occ1] = stored_colors[t1[occ1]]
            check1[occ1] = checks[t1[occ1]]
            color2[occ2] = stored_colors[t2[occ2]]
            check2[occ2] = checks[t2[occ2]]
            # Simulated lookup must be exact for every stored key...
            hit1 = check1[slots1] == checks
            hit2 = check2[slots2] == checks
            looked = np.where(hit1, color1[slots1], np.where(hit2, color2[slots2], -1))
            if not np.array_equal(looked, stored_colors):
                continue
            # ...and must miss for every identity key.
            if len(identity_keys):
                id_s1 = (identity_keys @ w1) % m
                id_s2 = (identity_keys @ w2) % m
                id_checks = identity_keys @ w3
                if np.any(check1[id_s1] == id_checks) or np.any(check2[id_s2] == id_checks):
                    continue
            return {
                "w1": w1, "w2": w2, "w3": w3,
                "color1": color1, "check1": check1,
                "color2": color2, "check2": check2,
                "table_size": m,
            }
        m = int(m * 1.5) | 1
    return None


def make_hash_lookup_model(hashed: dict, kernel_size: int) -> onnx.ModelProto:
    pad = kernel_size // 2
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    iota = np.arange(CHANNELS, dtype=np.int64).reshape(1, CHANNELS, 1, 1)
    table_size = hashed["table_size"]
    initializers = [
        numpy_helper.from_array(
            hashed["w1"].reshape(1, 1, kernel_size, kernel_size).astype(np.float32), name="W_h1"),
        numpy_helper.from_array(
            hashed["w2"].reshape(1, 1, kernel_size, kernel_size).astype(np.float32), name="W_h2"),
        numpy_helper.from_array(
            hashed["w3"].reshape(1, 1, kernel_size, kernel_size).astype(np.float32), name="W_h3"),
        numpy_helper.from_array(np.asarray([table_size], dtype=np.int64), name="mod_const"),
        numpy_helper.from_array(hashed["color1"], name="color1"),
        numpy_helper.from_array(hashed["check1"], name="check1"),
        numpy_helper.from_array(hashed["color2"], name="color2"),
        numpy_helper.from_array(hashed["check2"], name="check2"),
        numpy_helper.from_array(iota, name="iota"),
    ]
    conv_kwargs = {"kernel_shape": [kernel_size, kernel_size], "pads": [pad, pad, pad, pad]}
    nodes = [
        onnx.helper.make_node("ArgMax", ["input"], ["color_idx"], axis=1, keepdims=1),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Cast", ["color_idx"], ["color_f"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Add", ["color_f", "present"], ["dprime"]),
        onnx.helper.make_node("Conv", ["dprime", "W_h1"], ["h1"], **conv_kwargs),
        onnx.helper.make_node("Conv", ["dprime", "W_h2"], ["h2"], **conv_kwargs),
        onnx.helper.make_node("Conv", ["dprime", "W_h3"], ["h3"], **conv_kwargs),
        onnx.helper.make_node("Cast", ["h1"], ["h1_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", ["h2"], ["h2_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", ["h3"], ["h3_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Mod", ["h1_i", "mod_const"], ["slot1"]),
        onnx.helper.make_node("Mod", ["h2_i", "mod_const"], ["slot2"]),
        onnx.helper.make_node("Gather", ["color1", "slot1"], ["c1"], axis=0),
        onnx.helper.make_node("Gather", ["check1", "slot1"], ["k1"], axis=0),
        onnx.helper.make_node("Gather", ["color2", "slot2"], ["c2"], axis=0),
        onnx.helper.make_node("Gather", ["check2", "slot2"], ["k2"], axis=0),
        onnx.helper.make_node("Equal", ["h3_i", "k1"], ["hit1"]),
        onnx.helper.make_node("Equal", ["h3_i", "k2"], ["hit2"]),
        onnx.helper.make_node("Where", ["hit2", "c2", "color_idx"], ["inner_color"]),
        onnx.helper.make_node("Where", ["hit1", "c1", "inner_color"], ["out_color"]),
        onnx.helper.make_node("Equal", ["out_color", "iota"], ["onehot_bool"]),
        onnx.helper.make_node("Cast", ["onehot_bool"], ["onehot"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Mul", ["onehot", "present"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "hash_patch_lookup", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path, kernel_sizes: list[int], seed: int) -> HashLookupResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = load_task(task_path)
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = HashLookupResult(task=task_num, status="skipped", examples=len(examples))
    if not is_same_shape_task(data):
        result.reason = "input/output shapes differ"
        return result
    arrays = examples_to_arrays(examples)
    if arrays is None:
        result.reason = "one or more examples exceed 30x30"
        return result
    inputs, outputs = arrays
    for kernel_size in kernel_sizes:
        stored, identity, reason = learn_patch_map(inputs, outputs, kernel_size)
        if reason is not None:
            result.status = "unsolved"
            result.kernel_size = kernel_size
            result.reason = reason
            continue
        if not stored:
            # Pure identity tasks are better served by other templates.
            result.status = "unsolved"
            result.reason = "no non-identity patches (identity task)"
            continue
        rng = np.random.default_rng(seed + task_num * 1000 + kernel_size)
        hashed = find_hash(stored, identity, kernel_size, rng)
        if hashed is None:
            result.status = "unsolved"
            result.kernel_size = kernel_size
            result.patterns = len(stored) + len(identity)
            result.reason = f"no collision-free hash found for {len(stored)} stored patterns"
            continue
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_hash_lookup_model(hashed, kernel_size), model_path)
        try:
            memory, params, points = verify_model(model_path, examples, task_num)
        except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
            model_path.unlink(missing_ok=True)
            result.status = "failed"
            result.kernel_size = kernel_size
            result.patterns = len(stored) + len(identity)
            result.reason = str(exc)
            continue
        return HashLookupResult(
            task=task_num,
            status="solved",
            kernel_size=kernel_size,
            examples=len(examples),
            patterns=len(stored) + len(identity),
            stored=len(stored),
            table_size=hashed["table_size"],
            memory=memory,
            params=params,
            estimated_points=points,
            model_path=str(model_path),
        )
    result.status = result.status if result.status != "skipped" else "unsolved"
    result.reason = result.reason or f"not deterministic with kernels {kernel_sizes}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    parser.add_argument("--kernel-sizes", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--seed", type=int, default=20260611)
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"hash_patch_lookup_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results = []
    for idx, task_path in enumerate(task_paths, 1):
        result = build_task(task_path, model_dir, args.kernel_sizes, args.seed)
        results.append(result)
        if result.status == "solved":
            print(
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved "
                f"k={result.kernel_size} stored={result.stored}/{result.patterns} "
                f"table={result.table_size} mem={result.memory} params={result.params} "
                f"est_points={result.estimated_points:.3f}",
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
