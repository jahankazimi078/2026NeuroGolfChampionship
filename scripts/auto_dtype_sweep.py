#!/usr/bin/env python
"""Automated all-400-task golf sweep of the proven-safe local transforms:
  (T1) REDUNDANT CAST REMOVAL: for each Cast node X->Y, rewire Y's consumers to X
       and delete the Cast (saves the Y intermediate's bytes).
  (T2) CAST DTYPE REDUCTION: for each Cast producing FLOAT/FLOAT16, retarget its
       'to' attr to a cheaper dtype (FLOAT16, UINT8) when downstream still validates.

Every candidate is gated: exact on all examples + strictly cheaper + functionally
EQUIVALENT to the base (robust_equivalent) + runtime-CLEAN (no new (op,dtype) combo
vs base under shape inference, no value_info strip). Only fully-gated wins are written.

Usage: auto_dtype_sweep.py --base-dir DIR --out DIR [--task-ids ...] [--n 800]
"""
import argparse, glob, os, re, sys, copy
import onnx
from onnx import TensorProto, helper, shape_inference
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from golf_equiv import score_model  # noqa: E402
from equiv_gated_merge import robust_equivalent  # noqa: E402
from revalidate_overrides import op_dtype_combos, vi_count, static_ok  # noqa: E402

CHEAPER = [TensorProto.FLOAT16, TensorProto.UINT8]


def consumers(graph, name):
    out = []
    for n in graph.node:
        for i, inp in enumerate(n.input):
            if inp == name:
                out.append((n, i))
    return out


def cand_cast_removal(model, cast):
    """Rewire consumers of cast.output[0] to cast.input[0]; delete the cast node."""
    m = copy.deepcopy(model)
    g = m.graph
    src, dst = cast.input[0], cast.output[0]
    # find the matching node in the copy
    node = next((n for n in g.node if n.op_type == "Cast" and list(n.output) == [dst]), None)
    if node is None or dst == "output":
        return None
    for n in g.node:
        for i, inp in enumerate(n.input):
            if inp == dst:
                n.input[i] = src
    g.node.remove(node)
    # drop value_info for the removed tensor only (keeps the rest static)
    vis = [vi for vi in g.value_info if vi.name == dst]
    for vi in vis:
        g.value_info.remove(vi)
    return m


def cand_cast_downcast(model, cast, to_dtype):
    m = copy.deepcopy(model)
    g = m.graph
    dst = cast.output[0]
    if dst == "output":
        return None
    node = next((n for n in g.node if n.op_type == "Cast" and list(n.output) == [dst]), None)
    if node is None:
        return None
    for a in node.attribute:
        if a.name == "to":
            a.i = to_dtype
    # update value_info dtype for dst if present
    for vi in g.value_info:
        if vi.name == dst and vi.type.HasField("tensor_type"):
            vi.type.tensor_type.elem_type = to_dtype
    return m


def gate(cand_model, base_path, t, n):
    """Return (ok, cost_delta, points_delta) if fully gated, else (False, ...)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        cpath = f.name
    try:
        onnx.save(cand_model, cpath)
        try:
            cw, cm, cp, cpts = score_model(cpath, t)
        except Exception:
            return (False, None, None, cpath)
        if cm is None or cw != 0:
            return (False, None, None, cpath)
        bw, bm, bp, bpts = score_model(base_path, t)
        if bm is None or (cm + cp) >= (bm + bp):
            return (False, None, None, cpath)
        # runtime-clean
        new_combos = op_dtype_combos(cpath) - op_dtype_combos(base_path)
        if new_combos or vi_count(cpath) < vi_count(base_path):
            return (False, None, None, cpath)
        sok, _ = static_ok(cpath)
        if not sok:
            return (False, None, None, cpath)
        ok, ag, tot = robust_equivalent(cpath, base_path, t, n=n)
        if not ok:
            return (False, None, None, cpath)
        return (True, (bm + bp) - (cm + cp), cpts - bpts, cpath)
    finally:
        pass


DTYPE_BYTES = {TensorProto.FLOAT: 4, TensorProto.FLOAT16: 2, TensorProto.INT64: 8,
               TensorProto.INT32: 4, TensorProto.UINT8: 1, TensorProto.BOOL: 1,
               TensorProto.DOUBLE: 8, TensorProto.INT16: 2, TensorProto.INT8: 1}


def tensor_bytes(model_si):
    """name -> byte size from shape inference (0 if unknown)."""
    out = {}
    for vi in list(model_si.graph.value_info) + list(model_si.graph.output):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            continue
        elems = 1
        for d in tt.shape.dim:
            if not d.HasField("dim_value"):
                elems = 0
                break
            elems *= d.dim_value
        out[vi.name] = elems * DTYPE_BYTES.get(tt.elem_type, 4)
    return out


def sweep_task(base_path, t, out_dir, n):
    model = onnx.load(base_path)
    try:
        model_si = shape_inference.infer_shapes(model)
    except Exception:
        model_si = model
    tbytes = tensor_bytes(model_si)
    # only worthwhile casts: output tensor >= 400 bytes; try biggest first, cap 8
    casts = [c for c in model_si.graph.node if c.op_type == "Cast"
             and c.output and c.output[0] != "output" and tbytes.get(c.output[0], 0) >= 400]
    casts.sort(key=lambda c: tbytes.get(c.output[0], 0), reverse=True)
    casts = casts[:8]
    best = None  # (saved, points, cand_model)
    for cast in casts:
        cands = [cand_cast_removal(model, cast)]
        for dt in CHEAPER:
            cands.append(cand_cast_downcast(model, cast, dt))
        for cm in cands:
            if cm is None:
                continue
            ok, saved, pts, cpath = gate(cm, base_path, t, n)
            if os.path.exists(cpath):
                if ok and (best is None or saved > best[0]):
                    # keep this candidate file
                    best = (saved, pts, cpath)
                else:
                    os.remove(cpath)
    if best:
        dest = os.path.join(out_dir, f"task{t:03d}.onnx")
        os.replace(best[2], dest)
        return (saved := best[0], best[1], dest)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-ids", type=int, nargs="*")
    ap.add_argument("--n", type=int, default=800)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tasks = args.task_ids or list(range(1, 401))
    total_pts = 0.0
    wins = []
    for t in tasks:
        bp = os.path.join(args.base_dir, f"task{t:03d}.onnx")
        if not os.path.exists(bp):
            continue
        try:
            r = sweep_task(bp, t, args.out, args.n)
        except Exception as e:
            print(f"task{t:03d}: ERR {type(e).__name__}: {e}", flush=True)
            continue
        if r:
            saved, pts, dest = r
            total_pts += pts
            wins.append((t, saved, pts))
            print(f"task{t:03d}: WIN saved={saved} +{pts:.4f}", flush=True)
    print(f"\n=== {len(wins)} wins, predicted +{total_pts:.4f} ===")
    for t, s, p in wins:
        print(f"  task{t:03d} saved={s} +{p:.4f}")


if __name__ == "__main__":
    main()
