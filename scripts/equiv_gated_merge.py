#!/usr/bin/env python
"""Equivalence-gated merge: start from a PROVEN base submission, override a task
only with a strictly-cheaper candidate that is FUNCTIONALLY EQUIVALENT to the base
model (agrees on n random one-hot inputs). Equivalence => the override transfers to
hidden exactly as the proven base does. This is the SAFE way to beat the base
(unlike naive cheapest-merge, which adverse-selects non-transferring overfit graphs).

Usage:
  equiv_gated_merge.py --out DIR --base LABEL DIR JSON \
     --source LABEL DIR JSON [--source ...] [--n 2000] [--task-ids ...]
"""
import argparse, json, os, shutil, sys, zipfile
from collections import Counter
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402
from golf_equiv import _sess, _onehot, _gen_inputs, load_task  # noqa: E402


def robust_equivalent(cand_path, ref_path, task_id, n=2000, seed=0, min_ok=200):
    """Crash-robust functional equivalence. Compare cand vs ref on randomized
    in-distribution inputs. Skip inputs where the REF (proven base) itself throws
    (out-of-distribution for the task). If the CAND throws where ref succeeds, that
    is a disagreement -> not equivalent. Require all successful comparisons to agree
    and at least min_ok of them. Conservative: any disagreement/too-few -> reject."""
    task = load_task(task_id)
    sc = _sess(cand_path); sr = _sess(ref_path)
    inputs = _gen_inputs(task, n, seed)
    agree = 0; ok = 0
    for g in inputs:
        if not g or not g[0]:
            continue
        x = _onehot(g)
        try:
            b = (sr.run(["output"], {"input": x})[0] > 0.0)
        except Exception:
            continue  # ref OOD -> skip
        try:
            a = (sc.run(["output"], {"input": x})[0] > 0.0)
        except Exception:
            return (False, ok, ok)  # cand throws where ref works -> not equivalent
        ok += 1
        if np.array_equal(a, b):
            agree += 1
        else:
            return (False, agree, ok)
    return (agree == ok and ok >= min_ok, agree, ok)


def load(j):
    return {int(k): v for k, v in json.load(open(j)).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", nargs=3, required=True, metavar=("LABEL", "DIR", "JSON"))
    ap.add_argument("--source", nargs=3, action="append", required=True, metavar=("LABEL", "DIR", "JSON"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--task-ids", type=int, nargs="*")
    args = ap.parse_args()

    base_lbl, base_dir, base_json = args.base
    base_sc = load(base_json)
    sources = [(lbl, d, load(j)) for lbl, d, j in args.source]

    models_dir = os.path.join(args.out, "models")
    os.makedirs(models_dir, exist_ok=True)

    tasks = args.task_ids or list(range(1, 401))
    counts = Counter()
    overrides = []
    base_total = 0.0
    new_total = 0.0

    for t in range(1, 401):
        bf = os.path.join(base_dir, f"task{t:03d}.onnx")
        bpts = base_sc.get(t, [0, 1])[0]
        bwrong = base_sc.get(t, [0, 1])[1]
        # base model is the default
        chosen_dir, chosen_lbl, chosen_pts = base_dir, base_lbl, (bpts if bwrong == 0 else 0.0)

        if t in tasks and bwrong == 0 and os.path.exists(bf):
            # candidates strictly cheaper than base, sorted cheapest-first
            cands = []
            for lbl, d, sc in sources:
                v = sc.get(t)
                if not v or v[1] != 0:
                    continue
                if v[0] > bpts + 1e-9:
                    cf = os.path.join(d, f"task{t:03d}.onnx")
                    if os.path.exists(cf):
                        cands.append((v[0], lbl, cf))
            cands.sort(reverse=True)  # highest points (cheapest) first
            for pts, lbl, cf in cands:
                ok, agree, total = robust_equivalent(cf, bf, t, n=args.n)
                if ok:
                    chosen_dir, chosen_lbl, chosen_pts = os.path.dirname(cf), lbl, pts
                    overrides.append((t, lbl, bpts, pts, pts - bpts, agree, total))
                    break

        src = os.path.join(chosen_dir, f"task{t:03d}.onnx")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(models_dir, f"task{t:03d}.onnx"))
            counts[chosen_lbl] += 1
        base_total += (bpts if bwrong == 0 else 0.0)
        new_total += chosen_pts

    # zip
    zpath = os.path.join(args.out, "submission.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(os.listdir(models_dir)):
            if f.endswith(".onnx"):
                zf.write(os.path.join(models_dir, f), f)

    print(f"base={base_lbl} local={base_total:.3f}  ->  gated-merge local={new_total:.3f}  (+{new_total-base_total:.3f})")
    print(f"equivalence-gated overrides: {len(overrides)}")
    for t, lbl, bp, np_, dp, ag, tot in overrides:
        print(f"  task{t:03d}: {lbl} +{dp:.4f} ({bp:.3f}->{np_:.3f}) equiv {ag}/{tot}")
    print("source contributions:", dict(counts))
    print(f"zip: {zpath}")


if __name__ == "__main__":
    main()
