#!/usr/bin/env python
"""One-shot validator for a golfed candidate model. ACCEPT iff:
  (1) exact on ALL task examples (train+test+arc-gen), AND
  (2) strictly cheaper than the base model (memory+params), AND
  (3) functionally EQUIVALENT to the base on N random in-distribution inputs.
Equivalence to the proven base => guaranteed to transfer to the hidden test exactly
as the base does. Prints a clear ACCEPT/REJECT verdict and the cost delta.

Usage: golf_validate.py <candidate.onnx> <task_int> <base.onnx> [--n 2500]
"""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from golf_equiv import score_model  # noqa: E402
from equiv_gated_merge import robust_equivalent  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("task", type=int)
    ap.add_argument("base")
    ap.add_argument("--n", type=int, default=2500)
    args = ap.parse_args()

    cw, cm, cp, cpts = score_model(args.candidate, args.task)
    if cm is None:
        print(f"REJECT: candidate scorer returned None (wrong={cw}) — graph invalid or banned op / non-static shape")
        return
    if cw != 0:
        print(f"REJECT: candidate is WRONG on {cw} example(s) — not exact")
        return
    bw, bm, bp, bpts = score_model(args.base, args.task)
    base_cost = (bm + bp) if bm is not None else None
    cand_cost = cm + cp
    if base_cost is None:
        print("WARN: base scorer returned None; cannot compare cost")
    elif cand_cost >= base_cost:
        print(f"REJECT: not smaller. candidate cost {cand_cost} >= base {base_cost}")
        return

    ok, agree, tot = robust_equivalent(args.candidate, args.base, args.task, n=args.n)
    if not ok:
        print(f"REJECT: NOT functionally equivalent to base (agree {agree}/{tot}) — would risk non-transfer")
        return
    gain = cpts - bpts
    print(f"ACCEPT: exact + equivalent ({agree}/{tot}) + smaller. "
          f"cost {base_cost}->{cand_cost} (saved {base_cost-cand_cost}), points +{gain:.4f}")


if __name__ == "__main__":
    main()
