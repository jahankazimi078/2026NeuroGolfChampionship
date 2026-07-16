#!/usr/bin/env python3
"""Negative task349 probe: test whether the 30x30 halo cap is redundant."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "best_solution/runs/54559655/models/task349.onnx"
OUTDIR = ROOT / "data/processed/agent_task349_probe"
OUT = OUTDIR / "task349_drop_halo_cap.onnx"


def build():
    model = onnx.load(BASE)
    graph = model.graph
    nodes = []
    for node in graph.node:
        if node.output and node.output[0] == "halo3":
            assert node.op_type == "Min"
            continue
        ins = ["halo_u8" if x == "halo3" else x for x in node.input]
        rewritten = helper.make_node(node.op_type, ins, list(node.output))
        for attr in node.attribute:
            rewritten.attribute.append(attr)
        if node.name:
            rewritten.name = node.name
        nodes.append(rewritten)
    inits = [i for i in graph.initializer if i.name != "three_u8"]
    ng = helper.make_graph(nodes, graph.name, list(graph.input), list(graph.output), inits)
    result = helper.make_model(ng, opset_imports=list(model.opset_import))
    result.ir_version = model.ir_version
    onnx.checker.check_model(result, full_check=True)
    return result


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUT)
    print(OUT)
