#!/usr/bin/env python
"""Score a directory of taskNNN.onnx models against the local grader mirror.

For each task, runs score_model (exact-on-all-examples + memory+params via the
profiler path). Prints per-task points and the summed predicted public score,
treating any model that is wrong on >=1 example or that crashes the scorer as 0.

Usage: score_external_dir.py <models_dir> [--compare <other_dir>] [--json out.json]
"""
import argparse, glob, json, os, re, sys, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from golf_equiv import score_model  # noqa: E402


def score_dir(d):
    res = {}
    for f in sorted(glob.glob(os.path.join(d, "task*.onnx"))):
        m = re.search(r"task(\d{3})\.onnx", os.path.basename(f))
        if not m:
            continue
        t = int(m.group(1))
        try:
            wrong, mem, params, pts = score_model(f, t)
            if wrong != 0 or mem is None:
                res[t] = (0.0, wrong, mem, params, "WRONG" if wrong else "SCORE_NONE")
            else:
                res[t] = (pts, 0, mem, params, "ok")
        except Exception as e:
            res[t] = (0.0, -1, None, None, f"ERR:{type(e).__name__}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models_dir")
    ap.add_argument("--compare")
    ap.add_argument("--json")
    args = ap.parse_args()

    r = score_dir(args.models_dir)
    total = sum(v[0] for v in r.values())
    exact = sum(1 for v in r.values() if v[1] == 0)
    bad = {t: v for t, v in r.items() if v[1] != 0}
    print(f"{args.models_dir}: {len(r)} models, {exact} exact, predicted total = {total:.3f}")
    if bad:
        print(f"  NON-EXACT/ERROR ({len(bad)}): " + ", ".join(f"{t}({v[4]})" for t, v in sorted(bad.items())))

    if args.compare:
        rc = score_dir(args.compare)
        tc = sum(v[0] for v in rc.values())
        print(f"{args.compare}: predicted total = {tc:.3f}")
        # per-task deltas where external beats ours
        wins, losses = [], []
        allt = sorted(set(r) | set(rc))
        for t in allt:
            a = r.get(t, (0,))[0]
            b = rc.get(t, (0,))[0]
            if a > b + 1e-9:
                wins.append((t, b, a, a - b))
            elif b > a + 1e-9:
                losses.append((t, b, a, b - a))
        print(f"\nExternal beats current on {len(wins)} tasks (sum +{sum(w[3] for w in wins):.2f}), "
              f"current beats external on {len(losses)} tasks (sum +{sum(l[3] for l in losses):.2f})")

    if args.json:
        json.dump({str(t): v for t, v in r.items()}, open(args.json, "w"), indent=0)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
