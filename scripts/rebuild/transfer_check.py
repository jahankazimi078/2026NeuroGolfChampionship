#!/usr/bin/env python
"""Transfer-safety check: predict (offline, zero submissions) whether a rebuilt model
transfers to Kaggle's hidden examples, by comparing it to the hidden-validated BASE model
on IN-DISTRIBUTION inputs (raw example grids + color-permutations of them).

Rationale: the base model (from a transferring public pack) is correct on the hidden set.
A genuine rule rebuilt to be exact on all examples will ALSO agree with the base on raw +
color-permuted example inputs (the hidden set is drawn from the same position-anchored,
color-varied distribution). A memorizer / overfit rule (e.g. a hash over input masks) is
exact on the raw examples but DISAGREES under color permutation -> it will NOT transfer.

We deliberately EXCLUDE translate/random modes (those are out-of-distribution; disagreement
there does not predict non-transfer -- proven empirically).

Usage: transfer_check.py --wave-dir DIR --base-dir DIR [--task-ids ...] [-n 400]
Prints per-task agreement; flags tasks that disagree (predicted non-transfer).
"""
import argparse, os, re, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import onnx, onnxruntime as ort
import golf_equiv as G


def _sess(path):
    san = G.U.sanitize_model(onnx.load(path))
    o = ort.SessionOptions(); o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(san.SerializeToString(), o)


def _gen_indist(task, n, seed):
    """raw example grids + color permutations only (modes 0,1)."""
    rng = np.random.RandomState(seed)
    ex = G.load_task(task)
    ins = [e["input"] for e in (ex["train"] + ex["test"] + ex["arc-gen"])]
    palette = sorted({c for g in ins for row in g for c in row})
    out = []
    for g in ins:                       # every raw example input
        out.append([row[:] for row in g])
    for _ in range(n):                  # color permutations of random examples
        g = ins[rng.randint(len(ins))]
        nz = [c for c in palette if c != 0]; perm = nz[:]; rng.shuffle(perm)
        mp = {0: 0, **dict(zip(nz, perm))}
        out.append([[mp.get(c, c) for c in row] for row in g])
    return out


def check(cand_path, base_path, task, n=400, seed=0):
    sc = _sess(cand_path); sb = _sess(base_path)
    inputs = _gen_indist(task, n, seed)
    agree = total = 0
    for g in inputs:
        if not g or not g[0]:
            continue
        x = G._onehot(g); total += 1
        a = (sc.run(["output"], {"input": x})[0] > 0.0)
        b = (sb.run(["output"], {"input": x})[0] > 0.0)
        if np.array_equal(a, b):
            agree += 1
    return agree, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave-dir", required=True)
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--task-ids", type=int, nargs="*")
    ap.add_argument("-n", type=int, default=400)
    args = ap.parse_args()
    tasks = args.task_ids
    if not tasks:
        tasks = sorted(int(f[4:7]) for f in os.listdir(args.wave_dir)
                       if re.fullmatch(r"task\d{3}\.onnx", f))
    flagged = []
    for t in tasks:
        cand = os.path.join(args.wave_dir, f"task{t:03d}.onnx")
        base = os.path.join(args.base_dir, f"task{t:03d}.onnx")
        if not (os.path.exists(cand) and os.path.exists(base)):
            continue
        try:
            ag, tot = check(cand, base, t, args.n)
        except Exception as e:
            print(f"  t{t:03d}: ERROR {str(e)[:70]}"); flagged.append(t); continue
        tag = "OK " if ag == tot else "RISK"
        if ag != tot:
            flagged.append(t)
        print(f"  [{tag}] t{t:03d}: {ag}/{tot} agree with base on raw+color-perm")
    print(f"\nFLAGGED (predicted non-transfer): {flagged}")


if __name__ == "__main__":
    main()
