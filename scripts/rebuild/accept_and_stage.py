#!/usr/bin/env python
"""Independently re-verify minimal-rebuild wave artifacts, stage a submission.

For every taskNNN.onnx in --wave-dir:
  1. score_model(new) must report wrong==0 (exact on train+test+arc-gen).
  2. cost(new) must be strictly below cost(base model) (both measured exactly
     via the harness-mirroring profiler path, never trusted from agents).
  3. equivalent(new, base) on randomized in-distribution inputs as the
     transfer-safety signal; non-equivalent models are accepted only with
     --allow-nonequiv (they get listed for manual review either way).

Accepted models are layered over a copy of the base 400 into
<out>/models, a submission CSV+zip is produced, and the predicted public
score is printed (base public score + sum of measured per-task deltas).

Usage:
  accept_and_stage.py --wave-dir data/processed/rebuild_w1 \
    --base-dir best_solution/runs/53581199/models \
    --base-score SCORE --label rebuild_w1 [--allow-nonequiv] [--equiv-n 1500]
"""
import argparse
import csv
import datetime
import math
import os
import re
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from golf_equiv import equivalent, score_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave-dir", required=True)
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--base-score", type=float, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--equiv-n", type=int, default=1500)
    ap.add_argument("--allow-nonequiv", action="store_true")
    ap.add_argument("--task-ids", type=int, nargs="*")
    args = ap.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(ROOT, "data", "processed", f"{args.label}_{stamp}")
    models_dir = os.path.join(out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    cands = sorted(f for f in os.listdir(args.wave_dir) if re.fullmatch(r"task\d{3}\.onnx", f))
    if args.task_ids:
        keep = {f"task{t:03d}.onnx" for t in args.task_ids}
        cands = [f for f in cands if f in keep]

    accepted, review, rejected = [], [], []
    delta = 0.0
    for fn in cands:
        t = int(fn[4:7])
        new_path = os.path.join(args.wave_dir, fn)
        base_path = os.path.join(args.base_dir, fn)
        try:
            w_new, mem_n, par_n, pts_n = score_model(new_path, t)
        except Exception as e:
            rejected.append((t, f"score_model error: {e}"))
            continue
        if w_new != 0 or mem_n is None:
            rejected.append((t, f"not exact (wrong={w_new}) or unmeasurable"))
            continue
        w_base, mem_b, par_b, pts_b = score_model(base_path, t)
        cost_n, cost_b = mem_n + par_n, mem_b + par_b
        if cost_n >= cost_b:
            rejected.append((t, f"not smaller: new {cost_n} >= base {cost_b}"))
            continue
        ok, agree, total = equivalent(new_path, base_path, t, n=args.equiv_n)
        row = dict(task=t, cost_new=cost_n, cost_base=cost_b, pts_new=pts_n, pts_base=pts_b,
                   gain=pts_n - pts_b, equiv_ok=ok, agree=agree, total=total, path=new_path)
        if ok or args.allow_nonequiv:
            accepted.append(row)
            delta += row["gain"]
            if not ok:
                review.append(row)
        else:
            review.append(row)
            rejected.append((t, f"non-equivalent ({agree}/{total}); rerun with --allow-nonequiv to take it"))

    # stage: base 400 + accepted overrides
    for fn in sorted(os.listdir(args.base_dir)):
        if fn.endswith(".onnx"):
            shutil.copy2(os.path.join(args.base_dir, fn), os.path.join(models_dir, fn))
    for row in accepted:
        shutil.copy2(row["path"], os.path.join(models_dir, f"task{row['task']:03d}.onnx"))

    sub_dir = os.path.join(ROOT, "submissions")
    os.makedirs(sub_dir, exist_ok=True)
    zip_path = os.path.join(sub_dir, f"submission_{stamp}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(models_dir)):
            z.write(os.path.join(models_dir, fn), fn)
    csv_path = os.path.join(sub_dir, f"submission_{stamp}.csv")
    acc_by_task = {r["task"]: r for r in accepted}
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "memory", "params", "estimated_points", "model_path", "source_model_path"])
        for fn in sorted(os.listdir(models_dir)):
            t = int(fn[4:7])
            r = acc_by_task.get(t)
            src = r["path"] if r else os.path.join(args.base_dir, fn)
            pts = f"{r['pts_new']:.6f}" if r else ""
            w.writerow([fn[:-5], "", "", pts, os.path.join(models_dir, fn), src])

    print(f"\n=== {args.label}: {len(accepted)} accepted, {len(rejected)} rejected ===")
    for row in sorted(accepted, key=lambda r: -r["gain"]):
        flag = "" if row["equiv_ok"] else "  [NON-EQUIV — REVIEW]"
        print(f"  t{row['task']:03d} {row['cost_base']:>7} -> {row['cost_new']:>7}  +{row['gain']:.3f}  equiv {row['agree']}/{row['total']}{flag}")
    for t, why in rejected:
        print(f"  REJECT t{t:03d}: {why}")
    if review:
        print(f"\nNon-equivalent (manual review): {[r['task'] for r in review]}")
    print(f"\npredicted public score: {args.base_score + delta:.3f}  (base {args.base_score} + {delta:.3f})")
    print(f"staged models: {models_dir}\nzip: {zip_path}\ncsv: {csv_path}")


if __name__ == "__main__":
    main()
