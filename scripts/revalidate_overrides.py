#!/usr/bin/env python
"""Re-validate a set of candidate override models against a NEW proven base.

For each task, ACCEPT the candidate (override) iff ALL hold vs the new base:
  (1) exact on all examples + scorer returns a cost (not None),
  (2) strictly cheaper than the new base model,
  (3) functionally EQUIVALENT to the new base (robust_equivalent),
  (4) runtime-safe: no NEW (op_type, output_dtype) combo vs new base,
      value_info NOT stripped (count >= base's, i.e. static shapes present),
      and passes the onnx static shapecheck (no None/dim_param).

Prints per-task verdicts and writes accepted override paths to --out-json.
"""
import argparse, glob, json, os, re, sys
import onnx
from onnx import TensorProto

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from golf_equiv import score_model  # noqa: E402
from equiv_gated_merge import robust_equivalent  # noqa: E402


def op_dtype_combos(path):
    m = onnx.load(path)
    et = {}
    for vi in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input):
        if vi.type.HasField("tensor_type"):
            et[vi.name] = vi.type.tensor_type.elem_type
    out = set()
    for n in m.graph.node:
        for o in n.output:
            out.add((n.op_type, TensorProto.DataType.Name(et.get(o, 0))))
    return out


def vi_count(path):
    return len(onnx.load(path).graph.value_info)


def static_ok(path):
    """True iff onnx static shape inference yields all-static shapes (no None/dim_param)."""
    try:
        model = onnx.load(path)
        graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    except Exception as e:
        return False, f"infer_raised:{type(e).__name__}"
    tensor_map = {t.name: t for t in list(graph.input) + list(graph.value_info) + list(graph.output)}
    names = set(tensor_map)
    for node in graph.node:
        for o in node.output:
            if o:
                names.add(o)
    for tn in names:
        item = tensor_map.get(tn)
        if not item:
            return False, f"no_valueinfo:{tn}"
        tt = item.type.tensor_type
        if not item.type.HasField("tensor_type"):
            continue
        if not tt.HasField("shape"):
            return False, f"noshape:{tn}"
        for d in tt.shape.dim:
            if d.HasField("dim_param") or not d.HasField("dim_value") or d.dim_value <= 0:
                return False, f"badshape:{tn}"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--tasks", required=True, help="comma-separated task ints")
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--out-json")
    args = ap.parse_args()

    tasks = [int(x) for x in args.tasks.split(",") if x.strip()]
    accepted = {}
    total_gain = 0.0
    for t in tasks:
        base = os.path.join(args.base_dir, f"task{t:03d}.onnx")
        cand = os.path.join(args.cand_dir, f"task{t:03d}.onnx")
        if not (os.path.exists(base) and os.path.exists(cand)):
            print(f"task{t:03d}: SKIP (missing file)")
            continue
        try:
            cw, cm, cp, cpts = score_model(cand, t)
        except Exception as e:
            print(f"task{t:03d}: REJECT cand scorer raised {type(e).__name__}")
            continue
        if cm is None or cw != 0:
            print(f"task{t:03d}: REJECT not-exact/None (wrong={cw})")
            continue
        bw, bm, bp, bpts = score_model(base, t)
        if bm is None:
            print(f"task{t:03d}: WARN base None — cannot compare; skip")
            continue
        base_cost, cand_cost = bm + bp, cm + cp
        if cand_cost >= base_cost:
            print(f"task{t:03d}: REJECT not smaller ({cand_cost} >= {base_cost})")
            continue
        ok, agree, tot = robust_equivalent(cand, base, t, n=args.n)
        if not ok:
            print(f"task{t:03d}: REJECT not equivalent ({agree}/{tot})")
            continue
        # runtime-safety gates
        new_combos = op_dtype_combos(cand) - op_dtype_combos(base)
        bvi, cvi = vi_count(base), vi_count(cand)
        sok, sreason = static_ok(cand)
        flags = []
        if new_combos:
            flags.append(f"NEW_COMBO{sorted(new_combos)}")
        if cvi < bvi:
            flags.append(f"VI_STRIP({cvi}<{bvi})")
        if not sok:
            flags.append(f"STATIC_FAIL({sreason})")
        if flags:
            print(f"task{t:03d}: REJECT runtime-unsafe {flags} (would save {base_cost-cand_cost}, +{cpts-bpts:.4f})")
            continue
        gain = cpts - bpts
        total_gain += gain
        accepted[t] = cand
        print(f"task{t:03d}: ACCEPT saved {base_cost-cand_cost} (+{gain:.4f}) vi={cvi}>={bvi} combos_clean")

    print(f"\n=== {len(accepted)} accepted, predicted +{total_gain:.4f} ===")
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({str(k): v for k, v in accepted.items()}, f, indent=2)
        print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
