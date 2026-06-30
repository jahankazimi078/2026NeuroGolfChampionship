#!/usr/bin/env python
"""Lean harvest for minimal-rebuild waves.

Gate (the validated factory gate): a rebuilt taskNNN.onnx replaces the base model
iff (1) score_model reports wrong==0 (exact on ALL train+test+arc-gen) and
(2) cost(new) < cost(base), both measured via the harness-mirroring profiler path.

We DROP the equivalence-to-base check: empirically a genuine rule graph exact on all
~260 arc-gen examples transfers to the hidden set at full value, and the equiv check
both rejects good rebuilds (OOD disagreement) and can crash on the base model's own
OOD behaviour.

Stages base 400 + accepted overrides -> <out>/models, writes submission CSV+zip,
prints predicted score (base + sum of measured per-task deltas).
"""
import argparse, csv, datetime, os, re, shutil, sys, zipfile
import onnx  # noqa: E402
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from golf_equiv import score_model  # noqa: E402

# Ops that have caused Kaggle grader ERRORS (non-static shape inference -> calculate_memory
# returns None -> scorer crashes). Einsum confirmed (t298). Defer these to re-task without them.
RISKY_OPS = {"Einsum"}
# NOTE: grader crashes are usually op-CONFIGURATION (shape-inference) not op-type.
# Einsum confirmed (t298). t32 (wave-5/6) crashed despite using only ops present in
# safe base models (TopK/GatherElements config). Op-blacklisting can't catch those;
# rely on batch-submit + bisect-on-ERROR to localize, then re-task the culprit.


def model_ops(path):
    return {n.op_type for n in onnx.load(path).graph.node}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave-dir", required=True)
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--base-score", type=float, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--task-ids", type=int, nargs="*")
    ap.add_argument("--extra-wave-dir", nargs="*", default=[],
                    help="additional wave dirs whose taskNNN.onnx also override (later wins)")
    ap.add_argument("--include-risky", action="store_true",
                    help="include models using RISKY_OPS (Einsum); default defers them")
    args = ap.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(ROOT, "data", "processed", f"{args.label}_{stamp}")
    models_dir = os.path.join(out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # collect candidates: primary wave-dir + any extra dirs (later dirs win on conflict)
    wave_dirs = [args.wave_dir] + args.extra_wave_dir
    cand = {}  # task -> path
    for wd in wave_dirs:
        for f in sorted(os.listdir(wd)):
            if re.fullmatch(r"task\d{3}\.onnx", f):
                cand[int(f[4:7])] = os.path.join(wd, f)
    if args.task_ids:
        keep = set(args.task_ids)
        cand = {t: p for t, p in cand.items() if t in keep}

    accepted, rejected, deferred = [], [], []
    delta = 0.0
    for t in sorted(cand):
        new_path = cand[t]
        base_path = os.path.join(args.base_dir, f"task{t:03d}.onnx")
        risky = model_ops(new_path) & RISKY_OPS
        if risky and not args.include_risky:
            deferred.append((t, f"uses risky op(s) {sorted(risky)} -> re-task without them"))
            continue
        try:
            w_new, mem_n, par_n, pts_n = score_model(new_path, t)
        except Exception as e:
            rejected.append((t, f"score_model error: {str(e)[:80]}"))
            continue
        if w_new != 0 or mem_n is None:
            rejected.append((t, f"not exact (wrong={w_new}) or unmeasurable"))
            continue
        try:
            w_b, mem_b, par_b, pts_b = score_model(base_path, t)
        except Exception as e:
            rejected.append((t, f"base score error: {str(e)[:60]}"))
            continue
        cost_n, cost_b = mem_n + par_n, mem_b + par_b
        if cost_n >= cost_b:
            rejected.append((t, f"not smaller: new {cost_n} >= base {cost_b}"))
            continue
        accepted.append(dict(task=t, cost_new=cost_n, cost_base=cost_b,
                             pts_new=pts_n, pts_base=pts_b, gain=pts_n - pts_b, path=new_path))
        delta += pts_n - pts_b

    for fn in sorted(os.listdir(args.base_dir)):
        if fn.endswith(".onnx"):
            shutil.copy2(os.path.join(args.base_dir, fn), os.path.join(models_dir, fn))
    for r in accepted:
        shutil.copy2(r["path"], os.path.join(models_dir, f"task{r['task']:03d}.onnx"))

    sub_dir = os.path.join(ROOT, "submissions")
    os.makedirs(sub_dir, exist_ok=True)
    zip_path = os.path.join(sub_dir, f"submission_{stamp}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(models_dir)):
            z.write(os.path.join(models_dir, fn), fn)
    csv_path = os.path.join(sub_dir, f"submission_{stamp}.csv")
    acc_by = {r["task"]: r for r in accepted}
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "estimated_points", "model_path"])
        for fn in sorted(os.listdir(models_dir)):
            t = int(fn[4:7]); r = acc_by.get(t)
            w.writerow([fn[:-5], f"{r['pts_new']:.6f}" if r else "", os.path.join(models_dir, fn)])

    print(f"\n=== {args.label}: {len(accepted)} accepted, {len(rejected)} rejected ===")
    for r in sorted(accepted, key=lambda r: -r["gain"]):
        print(f"  t{r['task']:03d} {r['cost_base']:>7} -> {r['cost_new']:>7}  +{r['gain']:.3f}")
    for t, why in rejected:
        print(f"  REJECT t{t:03d}: {why}")
    for t, why in deferred:
        print(f"  DEFER  t{t:03d}: {why}")
    print(f"\naccepted tasks: {sorted(r['task'] for r in accepted)}")
    if deferred:
        print(f"deferred (risky-op, re-task): {sorted(t for t, _ in deferred)}")
    print(f"predicted public score: {args.base_score + delta:.3f}  (base {args.base_score} + {delta:.3f})")
    print(f"staged models: {models_dir}\nzip: {zip_path}\ncsv: {csv_path}")


if __name__ == "__main__":
    main()
