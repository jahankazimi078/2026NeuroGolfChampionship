#!/usr/bin/env python3
"""Collapse task066's three binary outer products with one UINT8 QLinearMatMul."""
from pathlib import Path
import sys
import zipfile

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "best_solution/runs/54589553/submission.zip"
OUT = ROOT / "data/processed/agent_task066_probe/task066_rank1_qlinear.onnx"


def build() -> Path:
    with zipfile.ZipFile(SOURCE) as zf:
        model = onnx.load_from_string(zf.read("task066.onnx"))

    remove_outputs = {"term0", "term1", "term2", "route_u8", "safe_name_244"}
    kept = [n for n in model.graph.node if not remove_outputs.intersection(n.output)]
    insert_at = next(i for i, n in enumerate(kept) if "safe_name_244" in n.input)

    # Unit scales and zero points make QLinearMatMul exactly the integer sum of
    # three binary outer products (range 0..3, so UINT8 cannot saturate).
    model.graph.initializer.append(
        numpy_helper.from_array(np.array(1, np.float32), "route_q_scale")
    )
    # safe_name_25_u8_subset is an existing scalar UINT8 zero.
    qzero = "safe_name_25_u8_subset"
    replacement = [
        helper.make_node("Concat", ["p0", "p1", "p2"], ["route_rows_u8"], axis=1),
        helper.make_node("Concat", ["q0", "q1", "q2"], ["route_cols_u8"], axis=1),
        helper.make_node(
            "QLinearMatMul",
            ["route_rows_u8", "route_q_scale", qzero,
             "route_cols_u8", "route_q_scale", qzero,
             "route_q_scale", qzero],
            ["route_sum_u8"],
        ),
        helper.make_node("Greater", ["route_sum_u8", qzero], ["safe_name_244"]),
    ]
    del model.graph.node[:]
    model.graph.node.extend(kept[:insert_at] + replacement + kept[insert_at:])

    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)
    return OUT


if __name__ == "__main__":
    sys.exit(0 if build() else 1)
