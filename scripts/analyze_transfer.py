"""Transfer analysis: which of the 300 submitted models earn public points.

1. Scores every model in best_solution/runs/53552144/models (memory, params, points).
2. Grid-level leave-one-out coverage for whole-grid lookup memorizers:
   an example is LOO-covered iff its exact input grid appears >=2 times across
   train+test+arc-gen (a memorizer built without it would still know it).
3. Patch-level LOO for the 22 hash-patch-lookup models (identity fallback):
   an example is LOO-covered iff the patch map learned from all OTHER examples
   still predicts it exactly.
Writes a JSON report under data/processed/transfer_analysis_<ts>/report.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

ROOT = Path(str(__import__('pathlib').Path(__file__).resolve().parents[1]))
RAW = ROOT / "data" / "raw" / "neurogolf-2026"
sys.path.insert(0, str(RAW / "neurogolf_utils"))
import neurogolf_utils as ng  # noqa: E402

MODELS = ROOT / "best_solution" / "runs" / "53552144" / "models"
OUT = ROOT / "data" / "processed" / f"transfer_analysis_{time.strftime('%Y%m%d_%H%M%S')}"
OUT.mkdir(parents=True, exist_ok=True)

FAMILIES = {
    "kron": [1],
    "conv": [15, 53, 73, 95, 127, 171, 220, 230, 261, 282, 317, 122],
    "gather_colormap": [16, 276, 309, 337],
    "geometric": [87, 140, 179, 223, 241, 307, 380, 150, 155, 135, 326],
    "dense_lookup": [58, 104, 248, 262, 266, 299, 357],
    "compact_lookup_b1": [3, 6, 7, 22, 26, 38, 39, 52, 56, 57, 60, 72, 81, 83, 100, 103,
                          111, 116, 123, 129, 130, 142, 144, 146, 149, 152, 153, 164, 167,
                          172, 180, 181, 186, 189, 194, 200, 207, 210, 211, 214, 225, 226,
                          227, 229, 235, 236, 257, 267, 271, 296, 304, 311, 314, 315, 316,
                          318, 321, 322, 327, 334, 336, 347, 360, 373, 385, 386, 395],
    "var_lookup_b1": [19, 32, 46, 48, 65, 67, 82, 106, 113, 114, 147, 174, 176, 178, 183,
                      188, 231, 237, 239, 247, 249, 258, 259, 263, 268, 272, 288, 289, 292,
                      295, 297, 298, 300, 301, 329, 332, 339, 344, 346, 352, 365, 375, 376,
                      388, 389, 394, 399],
    "compact_lookup_b2": [10, 20, 27, 28, 34, 35, 37, 40, 41, 42, 43, 44, 45, 47, 59, 61,
                          62, 68, 69, 78, 79, 99, 121, 136, 139, 143, 156, 160, 168, 169,
                          175, 190, 212, 217, 228, 242, 250, 253, 254, 260, 273, 277, 283,
                          294, 305, 323, 330, 331, 333, 341, 342, 343, 345, 351, 354, 356,
                          361, 362, 363, 368, 369, 372, 374, 381, 392, 393, 397],
    "var_lookup_b2": [21, 23, 30, 31, 49, 50, 84, 88, 90, 91, 109, 115, 124, 126, 131, 151,
                      166, 177, 184, 195, 197, 199, 201, 206, 213, 218, 238, 244, 245, 252,
                      256, 264, 274, 290, 291, 293, 308, 319, 320, 325, 348, 353, 355, 378,
                      384, 391, 396],
    "hash_patch_lookup": [4, 12, 70, 77, 86, 97, 98, 102, 105, 118, 120, 125, 162, 192, 193,
                          208, 222, 243, 265, 278, 302, 359],
    "single_templates": [246, 335, 269, 398, 108, 2, 251, 371, 232, 13, 51, 25, 270, 141, 93],
}
HASH_KERNEL = {4: 3, 12: 5, 70: 5, 77: 5, 86: 7, 97: 3, 98: 3, 102: 7, 105: 7, 118: 7,
               120: 3, 125: 7, 162: 5, 192: 3, 193: 3, 208: 5, 222: 3, 243: 5, 265: 5,
               278: 5, 302: 5, 359: 5}
GRID_LOOKUP_FAMILIES = ["dense_lookup", "compact_lookup_b1", "var_lookup_b1",
                        "compact_lookup_b2", "var_lookup_b2"]

HEIGHT, WIDTH = 30, 30


def load_all_examples(task_num: int) -> list[dict]:
    data = json.loads((RAW / f"task{task_num:03d}.json").read_text())
    return data["train"] + data["test"] + data["arc-gen"]


def score_model(task_num: int) -> tuple[int, int, float]:
    path = MODELS / f"task{task_num:03d}.onnx"
    sanitized = ng.sanitize_model(onnx.load(path))
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(OUT / f"profile_task{task_num:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    example = load_all_examples(task_num)[0]
    benchmark = ng.convert_to_numpy(example)
    session.run(["output"], {"input": benchmark["input"]})
    trace_path = session.end_profiling()
    memory, params = ng.score_network(sanitized, trace_path)
    Path(trace_path).unlink(missing_ok=True)
    if memory is None or params is None:
        raise RuntimeError(f"scoring failed for task {task_num}")
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return int(memory), int(params), float(points)


def grid_loo(task_num: int) -> dict:
    examples = load_all_examples(task_num)
    keys = [json.dumps(e["input"]) for e in examples]
    counts = Counter(keys)
    n = len(examples)
    covered = sum(1 for k in keys if counts[k] >= 2)
    singles = sum(1 for k, c in counts.items() if c == 1)
    return {"examples": n, "distinct_inputs": len(counts), "singleton_inputs": singles,
            "loo_coverage": covered / n}


def encode_dprime(grid: list[list[int]]) -> np.ndarray:
    arr = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    for r, row in enumerate(grid):
        for c, color in enumerate(row):
            arr[r, c] = color + 1
    return arr


def example_patch_records(example: dict, kernel_size: int):
    """Yield (key_bytes, out_color, center_color) for each active output cell."""
    pad = kernel_size // 2
    dprime = encode_dprime(example["input"])
    out = example["output"]
    padded = np.zeros((HEIGHT + 2 * pad, WIDTH + 2 * pad), dtype=np.uint8)
    padded[pad: pad + HEIGHT, pad: pad + WIDTH] = dprime
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
    windows = windows.reshape(HEIGHT, WIDTH, kernel_size * kernel_size)
    records = []
    for r, row in enumerate(out):
        for c, color in enumerate(row):
            records.append((windows[r, c].tobytes(), int(color), int(dprime[r, c]) - 1))
    return records


def patch_loo(task_num: int, kernel_size: int) -> dict:
    examples = load_all_examples(task_num)
    per_example = [example_patch_records(e, kernel_size) for e in examples]
    # multiplicity of each (key -> stored mapping) across examples (count example-level
    # occurrences so removing one example keeps keys seen elsewhere)
    key_example_count: Counter = Counter()
    for recs in per_example:
        for key in {key for key, _, _ in recs}:
            key_example_count[key] += 1
    covered = 0
    for recs in per_example:
        ok = True
        for key, out_color, center in recs:
            if out_color == center:
                continue  # identity fallback handles it even if patch unseen elsewhere
            if key_example_count[key] < 2:
                ok = False  # non-identity patch exists only in this example
                break
        if ok:
            covered += 1
    n = len(examples)
    return {"examples": n, "loo_coverage": covered / n}


def main() -> None:
    report: dict = {"per_model": {}, "families": {}}
    task_to_family = {}
    for fam, tasks in FAMILIES.items():
        for t in tasks:
            task_to_family[t] = fam

    all_tasks = sorted(task_to_family)
    assert len(all_tasks) == 300, len(all_tasks)
    for i, t in enumerate(all_tasks):
        memory, params, points = score_model(t)
        report["per_model"][t] = {"family": task_to_family[t], "memory": memory,
                                  "params": params, "points": round(points, 4)}
        if (i + 1) % 50 == 0:
            print(f"scored {i + 1}/300", flush=True)

    for fam in GRID_LOOKUP_FAMILIES:
        for t in FAMILIES[fam]:
            report["per_model"][t].update(grid_loo(t))
    for t in FAMILIES["hash_patch_lookup"]:
        report["per_model"][t].update(patch_loo(t, HASH_KERNEL[t]))
        print(f"patch LOO task {t} done", flush=True)

    for fam, tasks in FAMILIES.items():
        pts = sum(report["per_model"][t]["points"] for t in tasks)
        report["families"][fam] = {"tasks": len(tasks), "total_points": round(pts, 2)}

    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print("wrote", OUT / "report.json")


if __name__ == "__main__":
    main()
