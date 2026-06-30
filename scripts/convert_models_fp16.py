#!/usr/bin/env python
"""Prototype: convert existing float32 task models to float16 intermediates.

calculate_memory charges each intermediate tensor at its DECLARED dtype itemsize
(the profiler trace only contributes shapes), so declaring float tensors as
float16 halves the float share of memory. The graph input stays float32 (the
harness feeds float32); a single Cast feeds the fp16 graph, and a final Cast
restores a float32 'output' (free, since 'output' is excluded from memory).

Every converted model is validated for exactness on ALL examples (train + test +
arc-gen) through neurogolf_utils conventions before it is kept.

Usage:
  convert_models_fp16.py --models-dir <dir> [--task-ids 13 232 ...] [--out-dir <dir>]
"""
import argparse
import datetime
import json
import math
import os
import re
import sys
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw", "neurogolf-2026")
sys.path.insert(0, os.path.join(RAW_DIR, "neurogolf_utils"))
import neurogolf_utils as ngu  # noqa: E402

FLOAT = onnx.TensorProto.FLOAT
FLOAT16 = onnx.TensorProto.FLOAT16


def convert_to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    model = onnx.ModelProto.FromString(model.SerializeToString())  # deep copy
    graph = model.graph

    # 1. float32 initializers -> float16
    new_inits = []
    for init in graph.initializer:
        if init.data_type == FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float16)
            new_inits.append(numpy_helper.from_array(arr, init.name))
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    # 2. Constant nodes with float tensors -> float16; Cast-to-float -> float16
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == FLOAT:
                    arr = numpy_helper.to_array(attr.t).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr, attr.t.name))
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == FLOAT:
                    attr.i = FLOAT16
        elif node.op_type == "ConstantOfShape":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == FLOAT:
                    arr = numpy_helper.to_array(attr.t).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr, attr.t.name))

    # 3. reroute 'input' through a Cast to fp16
    cast_in = onnx.helper.make_node("Cast", ["input"], ["fp16_in"], to=FLOAT16)
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == "input":
                node.input[i] = "fp16_in"
    graph.node.insert(0, cast_in)

    # 4. final node now produces fp16; cast back to float32 'output'
    for node in graph.node:
        for i, name in enumerate(node.output):
            if name == "output":
                node.output[i] = "fp16_out"
    graph.node.append(onnx.helper.make_node("Cast", ["fp16_out"], ["output"], to=FLOAT))

    # 5. drop stale value_info (shape inference in scoring regenerates it)
    del graph.value_info[:]
    return model


def measure(model: onnx.ModelProto, runs: list[np.ndarray]):
    """Memory+params exactly as neurogolf_utils.score_network, plus exactness runs."""
    sanitized = ngu.sanitize_model(onnx.ModelProto.FromString(model.SerializeToString()))
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    with tempfile.TemporaryDirectory() as td:
        options.profile_file_prefix = os.path.join(td, "p")
        session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
        outputs = [(session.run(["output"], {"input": x})[0] > 0.0).astype(float) for x in runs]
        trace = session.end_profiling()
        memory, params = ngu.score_network(sanitized, trace)
    return memory, params, outputs


def load_runs(task_num):
    with open(os.path.join(RAW_DIR, f"task{task_num:03d}.json")) as f:
        examples = json.load(f)
    runs = []
    for ex in examples.get("train", []) + examples.get("test", []) + examples.get("arc-gen", []):
        bm = ngu.convert_to_numpy(ex)
        if bm:
            runs.append((bm["input"], bm["output"]))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--task-ids", type=int, nargs="*")
    ap.add_argument("--out-dir")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(
        ROOT, "data", "processed",
        "fp16_prototype_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)

    results = []
    for fname in sorted(os.listdir(args.models_dir)):
        m = re.fullmatch(r"task(\d{3})\.onnx", fname)
        if not m:
            continue
        task = int(m.group(1))
        if args.task_ids and task not in args.task_ids:
            continue
        path = os.path.join(args.models_dir, fname)
        model = onnx.load(path)
        runs = load_runs(task)
        inputs = [r[0] for r in runs]
        expected = [r[1] for r in runs]
        try:
            mem0, p0, out0 = measure(model, inputs)
            converted = convert_to_fp16(model)
            mem1, p1, out1 = measure(converted, inputs)
        except Exception as e:
            results.append({"task": task, "status": f"error: {e}"})
            print(f"task{task:03d}: ERROR {e}")
            continue
        base_ok = all(np.array_equal(o, e) for o, e in zip(out0, expected))
        conv_ok = all(np.array_equal(o, e) for o, e in zip(out1, expected))
        pts0 = max(1.0, 25.0 - math.log(max(1, mem0 + p0)))
        pts1 = max(1.0, 25.0 - math.log(max(1, mem1 + p1)))
        rec = {"task": task, "base_exact": base_ok, "fp16_exact": conv_ok,
               "mem_before": mem0, "params_before": p0, "points_before": pts0,
               "mem_after": mem1, "params_after": p1, "points_after": pts1,
               "gain": pts1 - pts0}
        results.append(rec)
        status = "OK" if conv_ok else "FP16-MISMATCH"
        print(f"task{task:03d}: {status} mem {mem0}->{mem1} params {p0}->{p1} "
              f"points {pts0:.3f}->{pts1:.3f} (gain {pts1 - pts0:+.3f})")
        if conv_ok and pts1 > pts0:
            onnx.save(converted, os.path.join(out_dir, "models", fname))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    kept = [r for r in results if r.get("fp16_exact") and r.get("gain", 0) > 0]
    print(f"\nkept {len(kept)} converted models in {out_dir}")
    print(f"total points gain on kept models: {sum(r['gain'] for r in kept):+.3f}")


if __name__ == "__main__":
    main()
