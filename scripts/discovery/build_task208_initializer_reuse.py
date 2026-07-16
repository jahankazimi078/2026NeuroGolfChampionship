#!/usr/bin/env python
"""Reuse broadcast-compatible task208 initializers to remove duplicate params."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / "best_solution/runs/54557871/models/task208.onnx"
DEFAULT_OUT = ROOT / "data/processed/task208_initializer_reuse/task208.onnx"


def build(base: Path, out: Path) -> None:
    model = onnx.load(base)
    graph = model.graph
    arrays = {item.name: numpy_helper.to_array(item) for item in graph.initializer}

    replacements = {
        "col_coords30": "idx30",
        "one_i": "c_start",
        "zero_u8": "upd0",
    }
    for old, new in replacements.items():
        if old not in arrays or new not in arrays:
            raise ValueError(f"missing expected initializer pair: {old}, {new}")
        if not np.array_equal(arrays[old].reshape(-1), arrays[new].reshape(-1)):
            raise ValueError(f"initializer values differ: {old}, {new}")

    for node in graph.node:
        for index, name in enumerate(node.input):
            if name in replacements:
                node.input[index] = replacements[name]

    kept = [item for item in graph.initializer if item.name not in replacements]
    del graph.initializer[:]
    graph.initializer.extend(kept)

    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    build(args.base, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
