#!/usr/bin/env python
"""Sweep: replace channel-axis ArgMax over the one-hot `input` (int64 [1,1,30,30]
= 7200B) with a 1x1 Conv weight=[0,1,..,9] (float32 [1,1,30,30] = 3600B). On a
one-hot input, sum(c*input[c]) == argmax_c input[c], so the result is identical;
the downstream consumer (usually a Cast) accepts float32 and casts 0..9 exactly.
Halves that intermediate. Every candidate is gated by golf_validate (exact +
equivalent to base + strictly smaller) so only transfer-safe swaps are kept.
"""
import argparse, glob, os, re, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np, onnx  # noqa: E402
from onnx import helper, TensorProto, numpy_helper  # noqa: E402
from golf_equiv import score_model  # noqa: E402
from equiv_gated_merge import robust_equivalent  # noqa: E402

INPUT_NAME = "input"
C = 10


def transform(model):
    """Return a new model with eligible ArgMax(input,axis=1) -> Conv, or None."""
    g = model.graph
    changed = False
    new_nodes = []
    wcount = 0
    extra_inits = []
    for node in g.node:
        if (node.op_type == "ArgMax" and len(node.input) == 1 and node.input[0] == INPUT_NAME):
            axis = 1
            keepdims = 1
            for a in node.attribute:
                if a.name == "axis":
                    axis = a.i
                if a.name == "keepdims":
                    keepdims = a.i
            if axis in (1, -3) and keepdims == 1:
                wname = f"_a2c_w{wcount}"; wcount += 1
                w = np.arange(C, dtype=np.float32).reshape(1, C, 1, 1)
                extra_inits.append(numpy_helper.from_array(w, wname))
                conv = helper.make_node("Conv", [INPUT_NAME, wname], [node.output[0]],
                                        name=node.output[0], kernel_shape=[1, 1])
                new_nodes.append(conv)
                changed = True
                continue
        new_nodes.append(node)
    if not changed:
        return None
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(extra_inits)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--task-ids", type=int, nargs="*")
    args = ap.parse_args()
    models_dir = os.path.join(args.out, "models")
    os.makedirs(models_dir, exist_ok=True)

    wins = []
    total = 0.0
    for f in sorted(glob.glob(os.path.join(args.base_dir, "task*.onnx"))):
        t = int(re.search(r"task(\d{3})", os.path.basename(f)).group(1))
        if args.task_ids and t not in args.task_ids:
            continue
        try:
            m = onnx.load(f)
            nm = transform(m)
            if nm is None:
                continue
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
                tp = tmp.name
            onnx.save(nm, tp)
            w, mem, params, pts = score_model(tp, t)
            if w != 0 or mem is None:
                os.unlink(tp); continue
            bw, bmem, bpar, bpts = score_model(f, t)
            if bmem is None or (mem + params) >= (bmem + bpar):
                os.unlink(tp); continue
            ok, ag, tot = robust_equivalent(tp, f, t, n=args.n)
            if not ok:
                os.unlink(tp); continue
            onnx.save(onnx.load(tp), os.path.join(models_dir, f"task{t:03d}.onnx"))
            os.unlink(tp)
            gain = pts - bpts
            total += gain
            wins.append((t, bmem + bpar, mem + params, gain))
            print(f"  task{t:03d}: {bmem+bpar} -> {mem+params} (+{gain:.4f})", flush=True)
        except Exception as e:
            print(f"  task{t:03d}: ERR {type(e).__name__}: {str(e)[:60]}", flush=True)
            continue

    print(f"\nARGMAX->CONV: {len(wins)} tasks, predicted +{total:.4f}")
    print("models ->", models_dir)


if __name__ == "__main__":
    main()
