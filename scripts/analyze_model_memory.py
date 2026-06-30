#!/usr/bin/env python
"""Dissect per-tensor memory of an ONNX model exactly as neurogolf_utils.calculate_memory does.

Usage: analyze_model_memory.py model.onnx [task_num]
Prints every counted tensor with bytes/dtype/shape, sorted descending, plus totals.
"""
import json
import math
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data", "raw", "neurogolf-2026", "neurogolf_utils"))
import neurogolf_utils as ngu  # noqa: E402


def dissect(path, task_num=None):
    model = onnx.load(path)
    sanitized = ngu.sanitize_model(model)
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    with tempfile.TemporaryDirectory() as td:
        options.profile_file_prefix = os.path.join(td, "prof")
        session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
        if task_num is not None:
            examples = json.load(open(os.path.join(
                ROOT, "data", "raw", "neurogolf-2026", f"task{task_num:03d}.json")))
            for ex in (examples.get("train", []) + examples.get("test", []) +
                       examples.get("arc-gen", [])):
                bm = ngu.convert_to_numpy(ex)
                if bm:
                    session.run(["output"], {"input": bm["input"]})
        else:
            x = np.zeros((1, 10, 30, 30), dtype=np.float32)
            session.run(["output"], {"input": x})
        trace_path = session.end_profiling()

        # replicate calculate_memory but keep per-tensor breakdown
        onnx.checker.check_model(sanitized, full_check=True)
        graph = onnx.shape_inference.infer_shapes(sanitized, strict_mode=True).graph
        node_outputs = {}
        op_of = {}
        tensor_names = set()
        for node in graph.node:
            node_outputs[node.name] = list(node.output)
            for out in node.output:
                if out:
                    tensor_names.add(out)
                    op_of[out] = node.op_type
        tensor_map = {t.name: t for t in list(graph.input) + list(graph.value_info) + list(graph.output)}
        tensor_names.update(tensor_map.keys())
        tensor_memory, tensor_dtypes, tensor_shapes = {}, {}, {}
        for name in tensor_names:
            item = tensor_map.get(name)
            if item is None or not item.type.HasField("tensor_type"):
                continue
            tt = item.type.tensor_type
            dims = [d.dim_value for d in tt.shape.dim]
            if name in ("input", "output"):
                continue
            np_dtype = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
            tensor_memory[name] = math.prod(dims) * np.dtype(np_dtype).itemsize if dims else np.dtype(np_dtype).itemsize
            tensor_dtypes[name] = np_dtype
            tensor_shapes[name] = dims
        with open(trace_path) as f:
            trace = json.load(f)
        for event in trace:
            if event.get("cat") != "Node" or "args" not in event:
                continue
            if "output_type_shape" not in event["args"]:
                continue
            nn = event.get("name").replace("_kernel_time", "")
            if nn not in node_outputs:
                continue
            for i, sd in enumerate(event["args"]["output_type_shape"]):
                if i >= len(node_outputs[nn]):
                    continue
                on = node_outputs[nn][i]
                if on not in tensor_dtypes:
                    continue
                itemsize = np.dtype(tensor_dtypes[on]).itemsize
                mem = itemsize * sum(math.prod(d) for d in sd.values())
                if mem > tensor_memory[on]:
                    tensor_shapes[on] = list(sd.values())
                tensor_memory[on] = max(tensor_memory[on], mem)
    params = ngu.calculate_params(sanitized)
    total = sum(tensor_memory.values())
    rows = sorted(tensor_memory.items(), key=lambda kv: -kv[1])
    print(f"== {path}")
    print(f"memory={total} params={params} points={max(1.0, 25.0 - math.log(max(1, total + params))):.3f}")
    print(f"{'bytes':>9}  {'dtype':>8}  {'op':>12}  shape  name")
    by_dtype = {}
    for name, mem in rows:
        dt = str(tensor_dtypes[name])
        by_dtype[dt] = by_dtype.get(dt, 0) + mem
        print(f"{mem:>9}  {dt:>8}  {op_of.get(name, '(io)'):>12}  {tensor_shapes[name]}  {name}")
    print("dtype totals:", by_dtype)
    print(f"tensor count: {len(rows)}")
    return total, params


if __name__ == "__main__":
    path = sys.argv[1]
    task = int(sys.argv[2]) if len(sys.argv) > 2 else None
    dissect(path, task)
