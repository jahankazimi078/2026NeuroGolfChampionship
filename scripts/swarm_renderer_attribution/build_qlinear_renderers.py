#!/usr/bin/env python3
"""Replace sparse renderer ConvInteger outputs with unit-scale UINT8 QLinearConv.

The source renderer inputs and weights are binary, so a unit-scale quantized
convolution produces exactly the same 0/1 tensor while avoiding an INT32 graph
output.  This is an output-contract attribution build, not a semantic rewrite.
"""
from pathlib import Path
import copy

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "data/processed/family_packed_sparse_projection_output_20260713_222319/models"
OUT_DIR = ROOT / "data/processed/swarm_renderer_attribution_20260713/models_qlinear_uint8"
FLOAT_DIR = ROOT / "data/processed/swarm_renderer_attribution_20260713/rejected_float_contract"
TASKS = (226, 245, 325)


def convert(task: int, float_output: bool = False) -> Path:
    src = onnx.load(SRC_DIR / f"task{task:03d}.onnx")
    nodes = [copy.deepcopy(n) for n in src.graph.node]
    tail = nodes[-1]
    if tail.op_type != "ConvInteger" or list(tail.output) != ["output"]:
        raise ValueError(f"task{task:03d}: unexpected tail {tail.op_type} {list(tail.output)}")

    qnames = ("render_x_scale", "render_x_zero", "render_w_scale",
              "render_w_zero", "render_y_scale", "render_y_zero")
    tail.op_type = "QLinearConv"
    tail.input[:] = [tail.input[0], qnames[0], qnames[1], tail.input[1],
                     qnames[2], qnames[3], qnames[4], qnames[5]]
    tail.name = "qlinear_uint8_output"
    if float_output:
        tail.output[:] = ["render_u8"]
        nodes.append(helper.make_node("Cast", ["render_u8"], ["output"],
                                      to=TensorProto.FLOAT,
                                      name="float_contract_output"))

    inits = [copy.deepcopy(x) for x in src.graph.initializer]
    inits.extend([
        numpy_helper.from_array(np.array(1.0, np.float32), qnames[0]),
        numpy_helper.from_array(np.array(0, np.uint8), qnames[1]),
        numpy_helper.from_array(np.array(1.0, np.float32), qnames[2]),
        numpy_helper.from_array(np.array(0, np.int8), qnames[3]),
        numpy_helper.from_array(np.array(1.0, np.float32), qnames[4]),
        numpy_helper.from_array(np.array(0, np.uint8), qnames[5]),
    ])
    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT if float_output else TensorProto.UINT8,
                                           [1, 10, 30, 30])
    graph = helper.make_graph(
        nodes, f"task{task:03d}_qlinear_uint8_renderer",
        [copy.deepcopy(src.graph.input[0])], [output], initializer=inits)
    model = helper.make_model(
        graph, opset_imports=[copy.deepcopy(x) for x in src.opset_import])
    model.ir_version = src.ir_version
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    out_dir = FLOAT_DIR if float_output else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"task{task:03d}.onnx"
    onnx.save(model, path)
    return path


if __name__ == "__main__":
    for task_id in TASKS:
        print(convert(task_id))
        print(convert(task_id, float_output=True))
