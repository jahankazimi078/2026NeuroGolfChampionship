#!/usr/bin/env python3
"""Signed sparse QLinear free-output assembly; task348 is the accepted build.

The task154 function is retained as the rejected first probe documenting why
fixed 15x15 background support cannot be dropped.
"""
from pathlib import Path
import copy

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "best_solution/runs/54664094/models"
OUT = ROOT / "data/processed/swarm_renderer_attribution_20260713/signed_sparse_family"


def qparams(prefix):
    vals = [
        (f"{prefix}_xs", np.array(1.0, np.float32)),
        (f"{prefix}_xz", np.array(0, np.uint8)),
        (f"{prefix}_ws", np.array(1.0, np.float32)),
        (f"{prefix}_wz", np.array(0, np.int8)),
        (f"{prefix}_ys", np.array(1.0, np.float32)),
        (f"{prefix}_yz", np.array(0, np.uint8)),
    ]
    return [numpy_helper.from_array(v, n) for n, v in vals], [n for n, _ in vals]


def finish(src, nodes, extra_inits, task):
    used = {name for n in nodes for name in n.input if name}
    inits = [copy.deepcopy(x) for x in src.graph.initializer if x.name in used]
    inits.extend(extra_inits)
    graph = helper.make_graph(
        nodes, f"task{task:03d}_signed_sparse_output",
        [copy.deepcopy(src.graph.input[0])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
        initializer=inits)
    model = helper.make_model(
        graph, opset_imports=[copy.deepcopy(x) for x in src.opset_import])
    model.ir_version = src.ir_version
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"task{task:03d}.onnx"
    onnx.save(model, path)
    return path


def task154():
    src = onnx.load(BASE / "task154.onnx")
    nodes = [copy.deepcopy(n) for n in src.graph.node[:28]]
    nodes.append(helper.make_node(
        "Concat", ["render_ones", "red_u8", "h_crop", "v_crop"],
        ["render_live"], axis=1))
    weights = np.zeros((10, 4, 1, 1), np.int8)
    weights[0, :, 0, 0] = [2, -2, -1, -1]
    weights[2, :, 0, 0] = [0, 2, -1, -1]
    weights[5, :, 0, 0] = [0, 0, 1, 1]
    qs, qn = qparams("render")
    nodes.append(helper.make_node(
        "QLinearConv",
        ["render_live", qn[0], qn[1], "render_weights", qn[2], qn[3],
         qn[4], qn[5]], ["output"], kernel_shape=[1, 1],
        pads=[0, 0, 20, 20]))
    extra = [numpy_helper.from_array(np.ones((1, 1, 10, 10), np.uint8),
                                     "render_ones"),
             numpy_helper.from_array(weights, "render_weights"), *qs]
    return finish(src, nodes, extra, 154)


def task348():
    src = onnx.load(BASE / "task348.onnx")
    nodes = [copy.deepcopy(src.graph.node[i])
             for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14)]
    nodes.extend([
        helper.make_node("And", ["gridrow", "gridcol"], ["valid"]),
        helper.make_node("Cast", ["valid"], ["valid_u"], to=TensorProto.UINT8),
        helper.make_node("And", ["tri", "valid"], ["tri_valid"]),
        helper.make_node("Cast", ["tri_valid"], ["tri_u"], to=TensorProto.UINT8),
        helper.make_node("And", ["tri_valid", "even"], ["seven_b"]),
        helper.make_node("Cast", ["seven_b"], ["seven_u"], to=TensorProto.UINT8),
        helper.make_node("Concat", ["valid_u", "tri_u", "seven_u"],
                         ["render_live"], axis=1),
    ])
    weights = np.zeros((10, 3, 1, 1), np.int8)
    weights[0, :, 0, 0] = [1, -1, 0]
    weights[7, :, 0, 0] = [0, 0, 1]
    weights[8, :, 0, 0] = [0, 1, -1]
    qs, qn = qparams("render")
    nodes.append(helper.make_node(
        "QLinearConv",
        ["render_live", qn[0], qn[1], "render_weights", qn[2], qn[3],
         qn[4], qn[5]], ["output"], kernel_shape=[1, 1],
        pads=[0, 0, 20, 20]))
    extra = [numpy_helper.from_array(weights, "render_weights"), *qs]
    return finish(src, nodes, extra, 348)


if __name__ == "__main__":
    print(task348())
