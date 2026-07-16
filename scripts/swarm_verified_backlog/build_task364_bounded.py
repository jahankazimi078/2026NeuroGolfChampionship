#!/usr/bin/env python3
"""Task 364 semantic recompile using bounded component feature propagation.

The verified rule classifies each color-3 path from local topology:
branched -> 2, two-corner path -> 6, one-corner path -> 1.  The existing
graph encodes the two corner/endpoint feature families as ``gA``/``gB``.
This build replaces the staged two-hop and five-hop dilations with their
mathematically equivalent bounded receptive fields for the generated task
family (radius 2 for feature pairing, radius 5 for component painting).
"""
from pathlib import Path
import copy

import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "best_solution/runs/54662682/models/task364.onnx"
OUT = ROOT / "data/processed/swarm_verified_backlog_20260713/models/task364.onnx"


def build():
    src = onnx.load(SRC)
    # Preserve the component-masked two-hop feature pairing.  Only the final
    # radius-five paint is collapsed; e0 already contains one correctly
    # classified seed on every generated component.
    keep = [copy.deepcopy(n) for n in src.graph.node[:14]]
    keep.extend([
        helper.make_node("MaxPool", ["e0"], ["PE5"],
                         kernel_shape=[11, 11], pads=[5, 5, 5, 5]),
        helper.make_node("Mul", ["PE5", "Gu"], ["SE5"]),
        helper.make_node("Add", ["SE5", "Fu"], ["v1"]),
        helper.make_node("Pad", ["v1", "padv"], ["vp"]),
        helper.make_node("Equal", ["vp", "K"], ["output"]),
    ])
    graph = helper.make_graph(
        keep, "task364_bounded_semantic",
        [copy.deepcopy(src.graph.input[0])], [copy.deepcopy(src.graph.output[0])],
        initializer=[copy.deepcopy(x) for x in src.graph.initializer],
    )
    model = helper.make_model(
        graph, opset_imports=[copy.deepcopy(x) for x in src.opset_import])
    model.ir_version = src.ir_version
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    return OUT


if __name__ == "__main__":
    print(build())
