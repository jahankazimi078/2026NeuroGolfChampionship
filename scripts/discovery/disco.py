#!/usr/bin/env python
"""Per-task algorithm-discovery helper for the NeuroGolf re-derivation campaign.

The proven franksunp model for each task is the FUNCTION ORACLE: it is exact on the
hidden test, so any candidate that is *robustly equivalent* to it transfers exactly.
Goal: build a graph that computes the SAME function far more cheaply.

CLI:
  disco.py show   <task>                 # visualize examples (input/output grids)
  disco.py ops    <task>                 # franksunp op histogram + cost breakdown
  disco.py oracle <task> <grid.json>     # run franksunp on a grid -> output grid
  disco.py probe  <task>                 # run franksunp on random in-dist inputs, print I/O
  disco.py validate <cand.onnx> <task>   # FULL gate: exact+cheaper+equiv+runtime-safe -> ACCEPT/REJECT

Importable:
  from disco import base_path, run_model, score, validate, show_task, gen_probe_inputs
"""
import argparse, json, math, os, sys, collections
import numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _active_best_dir():
    """Resolve the validation oracle from the promoted best submission metadata."""
    metadata_path = os.path.join(ROOT, "best_solution", "metadata.json")
    with open(metadata_path, encoding="utf-8") as f:
        submission_ref = str(json.load(f)["submission_ref"])
    models_dir = os.path.join(ROOT, "best_solution", "runs", submission_ref, "models")
    if not os.path.isdir(models_dir):
        raise FileNotFoundError(
            f"Promoted best models are missing for submission {submission_ref}: {models_dir}"
        )
    return models_dir


# A candidate must beat the currently promoted per-task model and match its proven function.
BASE_DIR = _active_best_dir()
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "data/raw/neurogolf-2026/neurogolf_utils"))
import neurogolf_utils as U  # noqa: E402
from golf_equiv import score_model  # noqa: E402
from equiv_gated_merge import robust_equivalent  # noqa: E402


def base_path(task):
    return os.path.join(BASE_DIR, f"task{task:03d}.onnx")


def load_task(task):
    return json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{task:03d}.json"))


def onehot(grid):
    H, W = len(grid), len(grid[0])
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(H):
        for c in range(W):
            x[0, grid[r][c], r, c] = 1.0
    return x


def _sess(path):
    san = U.sanitize_model(onnx.load(path))
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(san.SerializeToString(), o)


def run_model(path, grid):
    """Run an ONNX model on a single grid, return the argmax+cropped output grid (list[list[int]])."""
    H, W = len(grid), len(grid[0])
    s = _sess(path)
    y = s.run(["output"], {"input": onehot(grid)})[0]  # (1,10,30,30)
    idx = np.argmax(y[0], axis=0)  # (30,30)
    return [[int(idx[r][c]) for c in range(W)] for r in range(H)]


def oracle(task, grid):
    """Ground-truth output for `grid` under the proven franksunp model."""
    return run_model(base_path(task), grid)


def fmt_grid(g):
    return "\n".join("".join(str(c) for c in row) for row in g)


def show_task(task, n=4):
    t = load_task(task)
    ex = t["train"] + t["test"]
    print(f"### TASK {task:03d}: {len(t['train'])} train, {len(t['test'])} test, {len(t['arc-gen'])} arc-gen")
    sizes = collections.Counter((len(e["input"]), len(e["input"][0]),
                                 len(e["output"]), len(e["output"][0])) for e in ex + t["arc-gen"])
    print("  (inH,inW,outH,outW) histogram:", dict(sizes))
    for i, e in enumerate(ex[:n]):
        print(f"\n-- ex{i}: in {len(e['input'])}x{len(e['input'][0])} -> out {len(e['output'])}x{len(e['output'][0])}")
        print("INPUT:\n" + fmt_grid(e["input"]))
        print("OUTPUT:\n" + fmt_grid(e["output"]))


def show_ops(task):
    m = onnx.load(base_path(task))
    ops = collections.Counter(n.op_type for n in m.graph.node)
    w, mem, params, pts = score_model(base_path(task), task)
    print(f"### TASK {task:03d} franksunp base: {len(m.graph.node)} nodes, "
          f"mem={mem} params={params} cost={mem+params} pts={pts:.3f}")
    print("OPS:", dict(ops))
    print("\nNODES (op: inputs -> outputs):")
    for n in m.graph.node:
        print(f"  {n.op_type:16s} {list(n.input)} -> {list(n.output)}")


def gen_probe_inputs(task, n, seed=0):
    """In-distribution random grids (raw / color-permuted / translated / palette-matched random)."""
    from golf_equiv import _gen_inputs
    return _gen_inputs(load_task(task), n, seed)


def score(path, task):
    """(wrong, mem, params, points). mem is None if scorer rejects (banned op / non-static)."""
    return score_model(path, task)


# ---- runtime-safety helpers ----
# Global Kaggle-safe vocabulary: every (op_type, output_dtype) combo that appears in ANY
# of the 400 proven franksunp models (post strict shape-inference). A from-scratch graph is
# runtime-safe only if all its combos are in here (sufficient condition; final truth = isolated submit).
SAFE_VOCAB = set(json.load(open(os.path.join(os.path.dirname(__file__), "safe_vocab.json")))["combos"])


def _op_dtype_combos(path):
    """(op_type|DTYPE) strings for every node output, dtypes resolved via strict shape inference."""
    m = onnx.load(path)
    try:
        g = onnx.shape_inference.infer_shapes(m, strict_mode=True).graph
    except Exception:
        g = m.graph
    et = {}
    for vi in list(g.value_info) + list(g.output) + list(g.input):
        if vi.type.HasField("tensor_type"):
            et[vi.name] = vi.type.tensor_type.elem_type
    out = set()
    for nd in g.node:
        for o in nd.output:
            if o:
                out.add(f"{nd.op_type}|{TensorProto.DataType.Name(et.get(o, 0))}")
    return out


def _static_ok(path):
    try:
        model = onnx.load(path)
        graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    except Exception as e:
        return False, f"infer_raised:{type(e).__name__}"
    tmap = {t.name: t for t in list(graph.input) + list(graph.value_info) + list(graph.output)}
    names = set(tmap)
    for node in graph.node:
        for o in node.output:
            if o:
                names.add(o)
    for tn in names:
        item = tmap.get(tn)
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


def validate(cand, task, n=2500, verbose=True, equiv=True):
    """Gate. Returns (accepted: bool, info: dict). Prints a verdict if verbose.

    equiv=True  (SAFE): require robust equivalence to the franksunp oracle -> guaranteed transfer.
    equiv=False (AGGRESSIVE): require only exact-on-ALL-local-examples (train+test+arc-gen,
      the in-distribution set) + cheaper + runtime-safe. Allows graphs tuned to the real
      distribution (e.g. fewer flood steps than franksunp's adversarial robustness). Transfer is
      NOT guaranteed by the gate -> MUST be verified by an isolated/batched submission.
    """
    base = base_path(task)
    info = {"task": task, "mode": "equiv" if equiv else "aggressive"}
    try:
        cw, cm, cp, cpts = score(cand, task)
    except Exception as e:
        info["verdict"] = f"REJECT cand scorer raised {type(e).__name__}: {e}"
        if verbose: print(info["verdict"])
        return False, info
    if cm is None:
        info["verdict"] = f"REJECT: scorer returned None (wrong={cw}) -> banned op / non-static shape / invalid graph"
        if verbose: print(info["verdict"])
        return False, info
    if cw != 0:
        info["verdict"] = f"REJECT: WRONG on {cw} example(s) — not exact on train/test/arc-gen"
        if verbose: print(info["verdict"])
        return False, info
    bw, bm, bp, bpts = score(base, task)
    base_cost, cand_cost = bm + bp, cm + cp
    info.update(base_cost=base_cost, cand_cost=cand_cost, base_pts=bpts, cand_pts=cpts)
    if cand_cost >= base_cost:
        info["verdict"] = f"REJECT: not cheaper (cand {cand_cost} >= base {base_cost})"
        if verbose: print(info["verdict"])
        return False, info
    if equiv:
        ok, agree, tot = robust_equivalent(cand, base, task, n=n)
        info.update(equiv_ok=ok, agree=agree, tot=tot)
        if not ok:
            info["verdict"] = f"REJECT: NOT equivalent to base ({agree}/{tot}) — would risk non-transfer (scores 0 on hidden)"
            if verbose: print(info["verdict"])
            return False, info
    unsafe_combos = _op_dtype_combos(cand) - SAFE_VOCAB
    sok, sreason = _static_ok(cand)
    flags = []
    if unsafe_combos:
        flags.append(f"UNPROVEN_OP_DTYPE_COMBO{sorted(unsafe_combos)}")
    if not sok:
        flags.append(f"STATIC_SHAPE_FAIL({sreason})")
    info["runtime_flags"] = flags
    gain = cpts - bpts
    info["gain"] = gain
    if flags:
        info["verdict"] = (f"REJECT runtime-unsafe {flags} — WOULD crash whole submission. "
                           f"(was cheaper+equiv: saved {base_cost-cand_cost}, +{gain:.4f})")
        if verbose: print(info["verdict"])
        return False, info
    equiv_note = f"equivalent ({info['agree']}/{info['tot']})" if equiv else "exact-on-all-examples (AGGRESSIVE: submit-verify transfer!)"
    info["verdict"] = (f"ACCEPT: exact + {equiv_note} + cheaper + runtime-safe. "
                       f"cost {base_cost}->{cand_cost} (saved {base_cost-cand_cost}), points +{gain:.4f}")
    if verbose: print(info["verdict"])
    return True, info


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("show", "ops"):
        p = sub.add_parser(c); p.add_argument("task", type=int)
    po = sub.add_parser("oracle"); po.add_argument("task", type=int); po.add_argument("grid_json")
    pp = sub.add_parser("probe"); pp.add_argument("task", type=int); pp.add_argument("n", type=int, nargs="?", default=4)
    pv = sub.add_parser("validate"); pv.add_argument("cand"); pv.add_argument("task", type=int); pv.add_argument("--n", type=int, default=2500)
    pv.add_argument("--no-equiv", action="store_true", help="AGGRESSIVE: exact-on-examples only, drop franksunp-equivalence (submit-verify required)")
    args = ap.parse_args()
    if args.cmd == "show":
        show_task(args.task)
    elif args.cmd == "ops":
        show_ops(args.task)
    elif args.cmd == "oracle":
        grid = json.load(open(args.grid_json))
        print(fmt_grid(oracle(args.task, grid)))
    elif args.cmd == "probe":
        for g in gen_probe_inputs(args.task, args.n, seed=7):
            print("IN:\n" + fmt_grid(g))
            print("ORACLE-OUT:\n" + fmt_grid(oracle(args.task, g)))
            print("-" * 40)
    elif args.cmd == "validate":
        validate(args.cand, args.task, n=args.n, equiv=not args.no_equiv)


if __name__ == "__main__":
    main()
