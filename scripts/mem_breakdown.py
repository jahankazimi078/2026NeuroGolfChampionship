#!/usr/bin/env python
"""Per-tensor memory breakdown for a task's ONNX model (where the cost lives).

Runs the grader's profiler path, then reports each intermediate tensor's byte cost
(dtype x profiled element count), sorted descending, plus the producing node op.
This pinpoints the memory hogs an agent should target (e.g. a big float32
intermediate that could be bool/uint8/float16, or an eliminable full-grid tensor).
"""
import argparse, json, math, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data/raw/neurogolf-2026/neurogolf_utils"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np, onnx, onnxruntime as ort  # noqa: E402
import neurogolf_utils as U  # noqa: E402
from golf_equiv import load_task, _onehot  # noqa: E402


def breakdown(path, t):
    san = U.sanitize_model(onnx.load(path))
    o = ort.SessionOptions(); o.enable_profiling = True
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    with tempfile.TemporaryDirectory() as td:
        o.profile_file_prefix = os.path.join(td, "p")
        s = ort.InferenceSession(san.SerializeToString(), o)
        ex = load_task(t)
        U.verify_subset(s, ex["train"] + ex["test"])
        trace = s.end_profiling()
        graph = onnx.shape_inference.infer_shapes(san, strict_mode=True).graph
        # producer op per output tensor
        producer = {}
        for node in graph.node:
            for out in node.output:
                if out:
                    producer[out] = node.op_type
        tmap = {ti.name: ti for ti in list(graph.input) + list(graph.value_info) + list(graph.output)}
        dt = {}
        mem = {}
        for name, ti in tmap.items():
            if name in ("input", "output"):
                continue
            if not ti.type.HasField("tensor_type"):
                continue
            tt = ti.type.tensor_type
            if not tt.HasField("shape"):
                continue
            n = 1
            ok = True
            for d in tt.shape.dim:
                if not d.HasField("dim_value") or d.dim_value <= 0:
                    ok = False; break
                n *= d.dim_value
            if not ok:
                continue
            npd = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
            dt[name] = npd
            mem[name] = n * np.dtype(npd).itemsize
        # overlay profiled shapes (max)
        node_outputs = {nd.name: list(nd.output) for nd in graph.node}
        for ev in json.load(open(trace)):
            if ev.get("cat") != "Node" or "args" not in ev:
                continue
            if "output_type_shape" not in ev["args"]:
                continue
            nn = ev.get("name").replace("_kernel_time", "")
            if nn not in node_outputs:
                continue
            for i, sd in enumerate(ev["args"]["output_type_shape"]):
                if i >= len(node_outputs[nn]):
                    continue
                on = node_outputs[nn][i]
                if on not in dt:
                    continue
                isz = np.dtype(dt[on]).itemsize
                m = isz * sum(math.prod(dims) for dims in sd.values())
                mem[on] = max(mem.get(on, 0), m)
    rows = sorted(((b, name, str(dt.get(name)), producer.get(name, "?")) for name, b in mem.items()), reverse=True)
    return rows, sum(mem.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("task", type=int)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    rows, total = breakdown(args.path, args.task)
    print(f"task{args.task:03d}: total intermediate mem = {total}")
    print(f"{'bytes':>9}  {'dtype':>10}  {'op':>14}  tensor")
    for b, name, dtype, op in rows[:args.top]:
        print(f"{b:>9}  {dtype:>10}  {op:>14}  {name}")


if __name__ == "__main__":
    main()
