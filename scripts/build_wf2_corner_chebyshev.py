#!/usr/bin/env python3
"""Task 328: paint even-Chebyshev cells owned by the nearest corner marker.

A square input contains two to four nonzero markers, each at a distinct corner.
Each active cell is painted with its unique Manhattan-nearest corner's color when
its Chebyshev distance to that corner is even; Manhattan ties remain color 0.
The graph derives the active side length and all corner colors from the input.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT / "data/raw/neurogolf-2026/neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS))
import neurogolf_utils as U  # noqa: E402

TASK = 328
OUT = ROOT / "data/processed/wf2_corner_chebyshev"
MODEL = OUT / "models" / f"task{TASK:03d}.onnx"
F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8
I64 = TensorProto.INT64


def predict(g: np.ndarray) -> np.ndarray:
    n = g.shape[0]
    corners = [(0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)]
    markers = [(r, c, int(g[r, c])) for r, c in corners if g[r, c] != 0]
    out = np.zeros_like(g)
    for r in range(n):
        for c in range(n):
            ds = [(abs(r - y) + abs(c - x), max(abs(r - y), abs(c - x)), color)
                  for y, x, color in markers]
            nearest = min(d for d, _, _ in ds)
            winners = [(cheb, color) for d, cheb, color in ds if d == nearest]
            if len(winners) == 1 and winners[0][0] % 2 == 0:
                out[r, c] = winners[0][1]
    return out


def build_model() -> onnx.ModelProto:
    n = []
    ini = []

    def init(name: str, value, dtype=None) -> None:
        ini.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))

    def node(op: str, inputs, output: str, **attrs) -> None:
        n.append(helper.make_node(op, inputs, [output], **attrs))

    init("color_k", np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
    init("R", np.arange(30, dtype=np.float16).reshape(1, 30, 1))
    init("C", np.arange(30, dtype=np.float16).reshape(1, 1, 30))
    init("Ru", np.arange(30, dtype=np.uint8).reshape(1, 30, 1))
    init("Cu", np.arange(30, dtype=np.uint8).reshape(1, 1, 30))
    init("zero", 0, np.float16)
    init("zero32", 0, np.float32)
    init("one", 1, np.float16)
    init("two", 2, np.float16)
    init("u0", 0, np.uint8)
    init("u2", 2, np.uint8)
    init("u255", 255, np.uint8)
    init("i0", 0, np.int64)
    init("rng", np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1))

    # Scalar color map, active mask, and dynamic square side N.
    node("Conv", ["input", "color_k"], "cmap32")
    node("Cast", ["cmap32"], "cmap", to=F16)
    node("Squeeze", ["cmap"], "grid", axes=[0])  # (1,30,30)
    node("ReduceSum", ["input"], "present4", axes=[1], keepdims=1)
    node("Squeeze", ["present4"], "present", axes=[0])  # (1,30,30)
    node("ReduceSum", ["present4"], "row_widths", axes=[3], keepdims=0)
    node("ReduceMax", ["row_widths"], "N32", axes=[1, 2], keepdims=0)
    node("Cast", ["N32"], "N", to=F16)
    node("Sub", ["N", "one"], "n1")
    node("Cast", ["n1"], "n1_i", to=I64)
    node("Squeeze", ["n1_i"], "n1_idx", axes=[0])

    # Gather four dynamic corner colors without full-grid masks.
    node("Gather", ["grid", "i0"], "row0", axis=1)
    node("Gather", ["grid", "n1_idx"], "rown", axis=1)
    for tag, row, col in (("TL", "row0", "i0"), ("TR", "row0", "n1_idx"),
                          ("BL", "rown", "i0"), ("BR", "rown", "n1_idx")):
        node("Gather", [row, col], f"{tag}f", axis=1)
        node("Cast", [f"{tag}f"], f"{tag}c", to=U8)
        node("Greater", [f"{tag}f", "zero"], f"{tag}P")
        node("Not", [f"{tag}P"], f"{tag}A")

    # Pairwise strict Manhattan-nearest half-planes for square-corner sites.
    node("Add", ["R", "C"], "rc")
    node("Add", ["R", "R"], "row2")
    node("Add", ["C", "C"], "col2")
    node("Less", ["col2", "n1"], "left")
    node("Greater", ["col2", "n1"], "right")
    node("Less", ["row2", "n1"], "top")
    node("Greater", ["row2", "n1"], "bottom")
    node("Less", ["rc", "n1"], "diag_tl")
    node("Greater", ["rc", "n1"], "diag_br")
    node("Less", ["R", "C"], "above_diag")
    node("Greater", ["R", "C"], "below_diag")

    def owns(tag: str, tests) -> str:
        cur = f"{tag}P"
        for j, (absent, beats) in enumerate(tests):
            node("Or", [absent, beats], f"{tag}_ok{j}")
            node("And", [cur, f"{tag}_ok{j}"], f"{tag}_own{j}")
            cur = f"{tag}_own{j}"
        return cur

    ownership = {
        "TL": owns("TL", [("TRA", "left"), ("BLA", "top"), ("BRA", "diag_tl")]),
        "TR": owns("TR", [("TLA", "right"), ("BRA", "top"), ("BLA", "above_diag")]),
        "BL": owns("BL", [("BRA", "left"), ("TLA", "bottom"), ("TRA", "below_diag")]),
        "BR": owns("BR", [("BLA", "right"), ("TRA", "bottom"), ("TLA", "diag_br")]),
    }

    # Even Chebyshev-distance masks, kept in uint8 for compactness.
    node("Sub", ["n1", "R"], "nr")
    node("Sub", ["n1", "C"], "nc")
    node("Cast", ["nr"], "nru", to=U8)
    node("Cast", ["nc"], "ncu", to=U8)

    def even(a: str, b: str, tag: str) -> str:
        node("Max", [a, b], f"cheb_{tag}")
        node("Mod", [f"cheb_{tag}", "u2"], f"par_{tag}", fmod=0)
        node("Equal", [f"par_{tag}", "u0"], f"even_{tag}")
        return f"even_{tag}"

    evens = {
        "TL": even("Ru", "Cu", "TL"),
        "TR": even("Ru", "ncu", "TR"),
        "BL": even("nru", "Cu", "BL"),
        "BR": even("nru", "ncu", "BR"),
    }

    acc = "u0"
    for tag in ("TL", "TR", "BL", "BR"):
        node("And", [ownership[tag], evens[tag]], f"paint_{tag}")
        node("Where", [f"paint_{tag}", f"{tag}c", acc], f"acc_{tag}")
        acc = f"acc_{tag}"
    node("Greater", ["present", "zero32"], "inside")
    node("Where", ["inside", acc, "u255"], "paint")
    node("Unsqueeze", ["paint"], "paint4", axes=[0])
    node("Equal", ["paint4", "rng"], "output")

    graph = helper.make_graph(
        n, "wf2_corner_chebyshev",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        ini,
    )
    # Max/Mod on UINT8 become legal in opset 12, while Squeeze still accepts
    # its compact axes attribute.  This is the smallest compatible opset for
    # the primitive used below.
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = U._IR_VERSION
    onnx.checker.check_model(model, full_check=True)
    return model


def main() -> int:
    data = json.loads((ROOT / f"data/raw/neurogolf-2026/task{TASK:03d}.json").read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    assert all(np.array_equal(predict(np.asarray(e["input"])), np.asarray(e["output"])) for e in examples)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build_model(), MODEL)
    san = U.sanitize_model(onnx.load(MODEL))
    opts = ort.SessionOptions()
    opts.enable_profiling = True
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.profile_file_prefix = str(OUT / "profile")
    sess = ort.InferenceSession(san.SerializeToString(), opts)
    r1, w1, _ = U.verify_subset(sess, data["train"] + data["test"])
    r2, w2, _ = U.verify_subset(sess, data["arc-gen"])
    trace = sess.end_profiling()
    memory, params = U.score_network(san, trace)
    result = {
        "task": TASK, "right_count": r1 + r2, "wrong_count": w1 + w2,
        "memory": memory, "params": params,
        "estimated_points": max(1.0, 25.0 - math.log(memory + params)),
        "model_path": str(MODEL),
        "rule": "Paint a cell with its unique Manhattan-nearest corner marker iff that corner's Chebyshev distance is even; ties stay background.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if w1 + w2 == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
