#!/usr/bin/env python3
"""Compact safe narrow paths in the proven task133 variable-scale stamper."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "best_solution/runs/54559655/models/task133.onnx"
OUTDIR = ROOT / "data/processed/agent_task133_probe"
OUT = OUTDIR / "task133_compact.onnx"


def build() -> onnx.ModelProto:
    model = onnx.load(BASE)
    graph = model.graph
    nodes = []
    emitted_scode_u8 = False
    eq_casts = {f"eqNf{i}" for i in range(1, 5)}
    updf = {f"updf{i}" for i in range(1, 5)}
    updr = {f"updr{i}" for i in range(1, 5)}

    for node in graph.node:
        if node.output and node.output[0] in eq_casts | updf:
            continue
        if node.output and node.output[0] in updr:
            i = node.output[0][-1]
            if not emitted_scode_u8:
                nodes.append(helper.make_node("Cast", ["scode"], ["scode_u8"], to=TensorProto.UINT8))
                emitted_scode_u8 = True
            rewritten = helper.make_node(
                "Where", [f"eqN{i}", "scode_u8", "qzp"], list(node.output)
            )
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        if node.output and node.output[0] == "mrc":
            assert node.op_type == "Concat"
            nodes.append(helper.make_node("Cast", ["mr0"], ["mr0_i8"], to=TensorProto.INT8))
            nodes.append(helper.make_node("Cast", ["mc"], ["mc_i8"], to=TensorProto.INT8))
            rewritten = helper.make_node("Concat", ["mr0_i8", "mc_i8"], list(node.output), axis=3)
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        nodes.append(node)

    inits = []
    for init in graph.initializer:
        if init.name == "zeros2":
            inits.append(numpy_helper.from_array(np.zeros((10, 2), dtype=np.int8), "zeros2"))
        else:
            inits.append(init)

    new_graph = helper.make_graph(nodes, graph.name, list(graph.input), list(graph.output), inits)
    result = helper.make_model(new_graph, opset_imports=list(model.opset_import))
    result.ir_version = model.ir_version
    onnx.checker.check_model(result, full_check=True)
    return result


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUT)
    print(OUT)
