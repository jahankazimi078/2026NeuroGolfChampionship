#!/usr/bin/env python
"""Per-task cheapest-valid merge across multiple scored model sources.

Each source = (label, models_dir, scores_json) where scores_json was produced by
score_external_dir.py: {task: [points, wrong, mem, params, status]}.
For each task 1..400 pick, among sources whose model is EXACT locally (wrong==0,
points>0), the one with the highest points (== lowest memory+params). Stage the
winners into <out>/models, write submission.zip + a provenance CSV, and print the
predicted public total and the per-source contribution counts.

Usage:
  merge_cheapest.py --out data/processed/merge_X \
      --source sourceA data/external/datasets/sourceA_base /tmp/sourceA_scores.json \
      --source sourceB data/external/datasets/sourceB_base /tmp/sourceB_scores.json \
      ...
"""
import argparse, csv, json, os, shutil, zipfile
from collections import Counter


def load(j):
    d = json.load(open(j))
    return {int(k): v for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", nargs=3, action="append", metavar=("LABEL", "DIR", "JSON"),
                    required=True, help="label dir scores_json; priority = order given (ties -> earlier)")
    args = ap.parse_args()

    sources = [(lbl, d, load(j)) for lbl, d, j in args.source]
    models_dir = os.path.join(args.out, "models")
    os.makedirs(models_dir, exist_ok=True)

    chosen = {}  # task -> (label, dir, points)
    for t in range(1, 401):
        best = None  # (points, label, dir)
        for lbl, d, sc in sources:
            v = sc.get(t)
            if not v:
                continue
            pts, wrong = v[0], v[1]
            if wrong != 0 or pts <= 0:
                continue
            cand = os.path.join(d, f"task{t:03d}.onnx")
            if not os.path.exists(cand):
                continue
            # strictly greater wins; ties keep earlier source (priority)
            if best is None or pts > best[0] + 1e-9:
                best = (pts, lbl, d)
        if best:
            chosen[t] = best

    # stage
    prov = []
    total = 0.0
    counts = Counter()
    for t in range(1, 401):
        if t not in chosen:
            prov.append((t, "MISSING", 0.0))
            continue
        pts, lbl, d = chosen[t]
        shutil.copy(os.path.join(d, f"task{t:03d}.onnx"), os.path.join(models_dir, f"task{t:03d}.onnx"))
        total += pts
        counts[lbl] += 1
        prov.append((t, lbl, pts))

    # write provenance csv
    with open(os.path.join(args.out, "provenance.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "source", "points"])
        w.writerows(prov)

    # write submission zip
    n = len([f for f in os.listdir(models_dir) if f.endswith(".onnx")])
    zpath = os.path.join(args.out, "submission.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(os.listdir(models_dir)):
            if f.endswith(".onnx"):
                zf.write(os.path.join(models_dir, f), f)

    print(f"merged {n}/400 models -> {models_dir}")
    print(f"predicted total = {total:.3f}")
    print("source contributions:", dict(counts))
    missing = [t for t in range(1, 401) if t not in chosen]
    if missing:
        print(f"MISSING ({len(missing)}):", missing)
    print(f"zip: {zpath}")


if __name__ == "__main__":
    main()
