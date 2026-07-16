#!/usr/bin/env python3
"""Compact task054's dynamic 4x8 neighborhood index construction.

The proven model constructs row/column coordinates as int64 throughout and
materializes a charged (4,8,4) int64 ScatterND/GatherND index tensor.  All
coordinates are in [-1,30], so the offset arithmetic and reshapes can remain
int8; only the final index tensor needs one cast to int64 for ND indexing.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "best_solution/runs/54559655/models/task054.onnx"
OUTDIR = ROOT / "data/processed/agent_task054_probe"
OUT = OUTDIR / "task054_compact.onnx"


def build() -> onnx.ModelProto:
    model = onnx.load(BASE)
    graph = model.graph
    nodes = []
    for node in graph.node:
        if node.output and node.output[0] in {"safe_name_323", "safe_name_324"}:
            assert node.op_type == "Reshape"
            narrow = f"{node.input[0]}_i8"
            nodes.append(helper.make_node("Cast", [node.input[0]], [narrow], to=TensorProto.INT8))
            rewritten = helper.make_node("Reshape", [narrow, node.input[1]], list(node.output))
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        if node.output and node.output[0] == "safe_name_329":
            assert node.op_type == "Concat"
            nodes.append(node)
            nodes.append(
                helper.make_node(
                    "Cast", ["safe_name_329"], ["safe_name_329_i64"], to=TensorProto.INT64
                )
            )
            continue
        if node.op_type in {"GatherND", "ScatterND"} and "safe_name_329" in node.input:
            ins = ["safe_name_329_i64" if x == "safe_name_329" else x for x in node.input]
            rewritten = helper.make_node(node.op_type, ins, list(node.output))
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        nodes.append(node)

    replacements = {
        "safe_name_26": np.zeros((4, 8, 1), dtype=np.int8),
        "safe_name_28": np.asarray([[-1, -1, -1, 0, 0, 1, 1, 1]], dtype=np.int8),
        "safe_name_29": np.asarray([[-1, 0, 1, -1, 1, -1, 0, 1]], dtype=np.int8),
    }
    inits = []
    for init in graph.initializer:
        if init.name in replacements:
            inits.append(numpy_helper.from_array(replacements[init.name], init.name))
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
