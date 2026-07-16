#!/usr/bin/env python3
"""Strict validation primitives shared by NeuroGolf candidate gates.

The competition compares the complete thresholded output tensor, including cells
outside both the active input and active output grids.  Keeping that rule here
prevents crop- or argmax-based validation from accepting false equivalences.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np


FULL_SHAPE = (1, 10, 30, 30)


@dataclass
class ValidationCounts:
    supplied: int = 0
    evaluated: int = 0
    skipped_oversize: int = 0
    correct: int = 0
    wrong: int = 0
    crashes: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _grid_shape(grid: list[list[int]]) -> tuple[int, int]:
    if not grid or not grid[0]:
        return 0, 0
    return len(grid), len(grid[0])


def example_is_oversize(example: dict) -> bool:
    """Match the official harness: skip if input or output exceeds 30x30."""
    dimensions = (*_grid_shape(example["input"]), *_grid_shape(example["output"]))
    return max(dimensions, default=0) > 30


def onehot_grid(grid: list[list[int]]) -> np.ndarray:
    height, width = _grid_shape(grid)
    if not height or not width or max(height, width) > 30:
        raise ValueError(f"grid is empty or exceeds 30x30: {height}x{width}")
    result = np.zeros(FULL_SHAPE, dtype=np.float32)
    for row, cells in enumerate(grid):
        for col, color in enumerate(cells):
            result[0, int(color), row, col] = 1.0
    return result


def expected_tensor(example: dict) -> np.ndarray:
    if example_is_oversize(example):
        raise ValueError("officially skipped oversize example")
    return onehot_grid(example["output"]).astype(bool)


def threshold_full_output(raw_output: np.ndarray) -> np.ndarray:
    output = np.asarray(raw_output)
    if output.shape != FULL_SHAPE:
        raise ValueError(f"output shape {output.shape} != required {FULL_SHAPE}")
    return output > 0.0


def full_outputs_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Compare complete thresholded tensors; never crop to an active grid."""
    try:
        lhs = threshold_full_output(left)
        rhs = threshold_full_output(right)
    except ValueError:
        return False
    return bool(np.array_equal(lhs, rhs))


def validate_examples(session, examples: Iterable[dict]) -> ValidationCounts:
    counts = ValidationCounts()
    for example in examples:
        counts.supplied += 1
        if example_is_oversize(example):
            counts.skipped_oversize += 1
            continue
        counts.evaluated += 1
        try:
            actual = session.run(["output"], {"input": onehot_grid(example["input"])})[0]
            if np.array_equal(threshold_full_output(actual), expected_tensor(example)):
                counts.correct += 1
            else:
                counts.wrong += 1
        except Exception:
            counts.crashes += 1
            counts.wrong += 1
    return counts


def validate_task_splits(session, task: dict) -> dict[str, dict[str, int]]:
    result = {
        split: validate_examples(session, task.get(split, [])).to_dict()
        for split in ("train", "test", "arc-gen")
    }
    total = ValidationCounts()
    for counts in result.values():
        for field in total.__dataclass_fields__:
            setattr(total, field, getattr(total, field) + int(counts[field]))
    result["total"] = total.to_dict()
    return result
