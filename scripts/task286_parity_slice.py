#!/usr/bin/env python3
"""Build an isolated task286 checkerboard-reduction golf.

The proven graph finds the two marker colors by creating two full 25x25
uint8 grids with Where(checkerboard, marker_color_grid, 0), then ReduceMax.
This rewrite partitions the marker grid into its four stride-2 sublattices,
reduces each small slice, and Max-combines the two slices of each parity.
The final checkerboard Where and the packed connected-component closure are
unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from golf_equiv import score_model  # noqa: E402


def build(base_path: Path, out_path: Path) -> dict:
    model = onnx.load(base_path)
    old_outputs = {"v4681", "v4682", "v4683", "v4684"}
    old_indices = [i for i, node in enumerate(model.graph.node) if set(node.output) & old_outputs]
    if len(old_indices) != 4:
        raise RuntimeError(f"expected four old parity nodes, got {old_indices}")
    insert_at = min(old_indices)
    kept = [node for node in model.graph.node if not (set(node.output) & old_outputs)]

    names = {
        "ps_axes": np.asarray([2, 3], dtype=np.int64),
        "ps_ends": np.asarray([25, 25], dtype=np.int64),
        "ps_steps": np.asarray([2, 2], dtype=np.int64),
        "ps_start00": np.asarray([0, 0], dtype=np.int64),
        "ps_start11": np.asarray([1, 1], dtype=np.int64),
        "ps_start01": np.asarray([0, 1], dtype=np.int64),
        "ps_start10": np.asarray([1, 0], dtype=np.int64),
    }
    for name, value in names.items():
        model.graph.initializer.append(numpy_helper.from_array(value, name=name))

    new_nodes = []
    for suffix, start in (("00", "ps_start00"), ("11", "ps_start11"),
                          ("01", "ps_start01"), ("10", "ps_start10")):
        new_nodes.append(onnx.helper.make_node(
            "Slice", ["v4680", start, "ps_ends", "ps_axes", "ps_steps"],
            [f"ps_{suffix}"], name=f"ps_{suffix}",
        ))
        new_nodes.append(onnx.helper.make_node(
            "ReduceMax", [f"ps_{suffix}", "ps_axes"], [f"ps_m{suffix}"],
            name=f"ps_m{suffix}", keepdims=1,
        ))
    # Preserve the names consumed by the untouched final checkerboard Where.
    new_nodes.extend([
        onnx.helper.make_node("Max", ["ps_m00", "ps_m11"], ["v4682"], name="v4682"),
        onnx.helper.make_node("Max", ["ps_m01", "ps_m10"], ["v4684"], name="v4684"),
    ])
    rebuilt = kept[:insert_at] + new_nodes + kept[insert_at:]
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out_path)
    base_score = score_model(str(base_path), 286)
    cand_score = score_model(str(out_path), 286)
    result = {
        "base": str(base_path),
        "candidate": str(out_path),
        "base_nodes": len(onnx.load(base_path).graph.node),
        "candidate_nodes": len(model.graph.node),
        "base_score": base_score,
        "candidate_score": cand_score,
        "gain": None if cand_score[3] is None else cand_score[3] - base_score[3],
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "best_solution/runs/54559655/models/task286.onnx"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/task286_parity_slice/task286.onnx"))
    args = ap.parse_args()
    result = build(Path(args.base), Path(args.out))
    metrics = Path(args.out).parent / "metrics.json"
    metrics.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
    main()
