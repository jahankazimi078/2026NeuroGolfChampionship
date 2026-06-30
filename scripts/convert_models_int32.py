#!/usr/bin/env python
"""Prototype: downcast int64 intermediates/initializers to int32 (4B vs 8B).

Keeps int64 where ONNX mandates it: shape-feeding inputs (Reshape/Expand/Tile/
ConstantOfShape) and ArgMax/ArgMin outputs (a Cast to int32 is inserted after
those so downstream ops run in int32). Validated for exactness on all examples.

Usage: convert_models_int32.py --models-dir <dir> --task-ids 4 ... [--fp16-too]
"""
import argparse
import datetime
import json
import math
import os
import re
import sys

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_models_fp16 import measure, load_runs, convert_to_fp16  # noqa: E402

INT64 = onnx.TensorProto.INT64
INT32 = onnx.TensorProto.INT32

# input slots that must stay int64 in opset 10
SHAPE_SLOTS = {("Reshape", 1), ("Expand", 1), ("Tile", 1), ("ConstantOfShape", 0),
               ("OneHot", 1), ("Upsample", 1), ("Unsqueeze", 1), ("Squeeze", 1)}


def convert_to_int32(model: onnx.ModelProto) -> onnx.ModelProto:
    model = onnx.ModelProto.FromString(model.SerializeToString())
    graph = model.graph
    keep64 = set()
    for node in graph.node:
        for slot, name in enumerate(node.input):
            if (node.op_type, slot) in SHAPE_SLOTS:
                keep64.add(name)

    new_inits = []
    for init in graph.initializer:
        if init.data_type == INT64 and init.name not in keep64:
            arr = numpy_helper.to_array(init)
            if arr.size and (arr.max() > 2**31 - 1 or arr.min() < -2**31):
                new_inits.append(init)
                continue
            new_inits.append(numpy_helper.from_array(arr.astype(np.int32), init.name))
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    new_nodes = []
    for node in graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == INT64 and node.output[0] not in keep64:
                    attr.i = INT32
        elif node.op_type == "Constant":
            for attr in node.attribute:
                if (attr.name == "value" and attr.t.data_type == INT64
                        and node.output[0] not in keep64):
                    arr = numpy_helper.to_array(attr.t)
                    attr.t.CopyFrom(numpy_helper.from_array(arr.astype(np.int32), attr.t.name))
        new_nodes.append(node)
        if node.op_type in ("ArgMax", "ArgMin"):
            # mandated int64 output; bridge to int32 for downstream ops
            out = node.output[0]
            bridged = out + "_i32"
            cast = onnx.helper.make_node("Cast", [out], [bridged], to=INT32)
            new_nodes.append(cast)
            for other in graph.node:
                if other is node or other.op_type == "Cast" and other.input[0] == out:
                    continue
                for i, name in enumerate(other.input):
                    if name == out:
                        other.input[i] = bridged
    del graph.node[:]
    graph.node.extend(new_nodes)
    del graph.value_info[:]
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--task-ids", type=int, nargs="*")
    ap.add_argument("--fp16-too", action="store_true")
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(
        ROOT, "data", "processed",
        "int32_prototype_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    results = []
    for fname in sorted(os.listdir(args.models_dir)):
        m = re.fullmatch(r"task(\d{3})\.onnx", fname)
        if not m:
            continue
        task = int(m.group(1))
        if args.task_ids and task not in args.task_ids:
            continue
        model = onnx.load(os.path.join(args.models_dir, fname))
        runs = load_runs(task)
        inputs = [r[0] for r in runs]
        expected = [r[1] for r in runs]
        try:
            mem0, p0, _ = measure(model, inputs)
            conv = convert_to_int32(model)
            if args.fp16_too:
                conv = convert_to_fp16(conv)
            mem1, p1, out1 = measure(conv, inputs)
        except Exception as e:
            print(f"task{task:03d}: ERROR {e}")
            results.append({"task": task, "status": f"error: {e}"})
            continue
        ok = all(np.array_equal(o, e) for o, e in zip(out1, expected))
        pts0 = max(1.0, 25.0 - math.log(max(1, mem0 + p0)))
        pts1 = max(1.0, 25.0 - math.log(max(1, mem1 + p1)))
        print(f"task{task:03d}: {'OK' if ok else 'MISMATCH'} mem {mem0}->{mem1} "
              f"params {p0}->{p1} points {pts0:.3f}->{pts1:.3f} (gain {pts1 - pts0:+.3f})")
        results.append({"task": task, "exact": ok, "mem_before": mem0, "mem_after": mem1,
                        "params_before": p0, "params_after": p1,
                        "points_before": pts0, "points_after": pts1, "gain": pts1 - pts0})
        if ok and pts1 > pts0:
            onnx.save(conv, os.path.join(out_dir, "models", fname))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
