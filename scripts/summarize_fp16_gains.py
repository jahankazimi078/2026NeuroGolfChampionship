#!/usr/bin/env python
"""Join fp16 conversion metrics with the transfer-analysis family report and
summarize points gains per family (public-scoring families vs memorizers)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
metrics_path = sys.argv[1]
report_path = os.path.join(ROOT, "data", "processed",
                           "transfer_analysis_20260610_181425", "report.json")
metrics = json.load(open(metrics_path))
fam_of = {int(t): v["family"] for t, v in json.load(open(report_path))["per_model"].items()}

PUBLIC_FAMILIES = {"kron", "conv", "gather_colormap", "geometric",
                   "single_templates", "hash_patch_lookup"}
by_fam = {}
for r in metrics:
    if "gain" not in r:
        continue
    fam = fam_of.get(r["task"], "unknown")
    gain = r["gain"] if (r.get("fp16_exact") and r["gain"] > 0) else 0.0
    d = by_fam.setdefault(fam, {"n": 0, "n_improved": 0, "gain": 0.0, "mismatch": 0})
    d["n"] += 1
    if gain > 0:
        d["n_improved"] += 1
        d["gain"] += gain
    if not r.get("fp16_exact"):
        d["mismatch"] += 1

pub_total = 0.0
mem_total = 0.0
for fam, d in sorted(by_fam.items()):
    tag = "PUBLIC" if fam in PUBLIC_FAMILIES else "memorizer(0 pts public)"
    print(f"{fam:22s} {tag:24s} models={d['n']:3d} improved={d['n_improved']:3d} "
          f"fp16_mismatch={d['mismatch']:2d} gain={d['gain']:+8.3f}")
    if fam in PUBLIC_FAMILIES:
        pub_total += d["gain"]
    else:
        mem_total += d["gain"]
print(f"\nexpected PUBLIC score gain (fp16 only): {pub_total:+.3f}")
print(f"local-only gain on memorizer families (no public effect): {mem_total:+.3f}")
