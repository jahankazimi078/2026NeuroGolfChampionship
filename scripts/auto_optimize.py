#!/usr/bin/env python
"""Zero-agent automated graph golf on a base submission.

For each taskNNN.onnx in --base-dir, try onnxsim.simplify, onnxscript.optimizer,
and onnxoptimizer (all semantics-preserving). Keep the smallest variant that is
(a) exact on all examples, (b) strictly cheaper than the base, and (c) functionally
EQUIVALENT to the base model on ~1500 random in-distribution inputs (guarantees
hidden-transfer parity with the proven base). Writes accepted models to --out/models
and prints per-task gains + predicted delta.
"""
import argparse, copy, glob, os, re, sys, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import onnx  # noqa: E402
from golf_equiv import score_model  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from equiv_gated_merge import robust_equivalent  # noqa: E402

import tempfile


def cost_of(path, t):
    wrong, mem, params, pts = score_model(path, t)
    if wrong != 0 or mem is None:
        return None, None
    return mem + params, pts


def variants(model):
    out = []
    try:
        from onnxsim import simplify
        m2, ok = simplify(copy.deepcopy(model))
        if ok:
            out.append(("onnxsim", m2))
    except Exception:
        pass
    try:
        import onnxscript.optimizer as oso
        m2 = oso.optimize(copy.deepcopy(model))
        out.append(("onnxscript", m2))
    except Exception:
        pass
    try:
        import onnxoptimizer
        m2 = onnxoptimizer.optimize(copy.deepcopy(model))
        out.append(("onnxoptimizer", m2))
    except Exception:
        pass
    # stacked: onnxsim then onnxscript
    try:
        from onnxsim import simplify
        import onnxscript.optimizer as oso
        m2, ok = simplify(copy.deepcopy(model))
        if ok:
            m3 = oso.optimize(m2)
            out.append(("sim+script", m3))
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-ids", type=int, nargs="*")
    ap.add_argument("--n", type=int, default=1500)
    args = ap.parse_args()

    models_dir = os.path.join(args.out, "models")
    os.makedirs(models_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.base_dir, "task*.onnx")))
    total_gain = 0.0
    wins = []
    for f in files:
        t = int(re.search(r"task(\d{3})", os.path.basename(f)).group(1))
        if args.task_ids and t not in args.task_ids:
            continue
        base_cost, base_pts = cost_of(f, t)
        if base_cost is None:
            continue
        model = onnx.load(f)
        best = None  # (cost, pts, name, path)
        for name, vm in variants(model):
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
                tp = tmp.name
            try:
                onnx.save(vm, tp)
                c, p = cost_of(tp, t)
                if c is None or c >= base_cost:
                    continue
                ok, agree, tot = robust_equivalent(tp, f, t, n=args.n)
                if not ok:
                    continue
                if best is None or c < best[0]:
                    if best:
                        os.unlink(best[3])
                    best = (c, p, name, tp)
                else:
                    os.unlink(tp)
            except Exception:
                if os.path.exists(tp):
                    os.unlink(tp)
                continue
        if best:
            c, p, name, tp = best
            onnx.save(onnx.load(tp), os.path.join(models_dir, f"task{t:03d}.onnx"))
            os.unlink(tp)
            gain = p - base_pts
            total_gain += gain
            wins.append((t, name, base_cost, c, gain))
            print(f"  task{t:03d}: {name} {base_cost}->{c} (+{gain:.4f})", flush=True)

    print(f"\nAUTO-OPT: {len(wins)} tasks shrunk, predicted +{total_gain:.4f}")
    print("models ->", models_dir)


if __name__ == "__main__":
    main()
