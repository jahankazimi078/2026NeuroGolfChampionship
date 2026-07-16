#!/usr/bin/env python3
"""Probe task364 topology-seed and component propagation prefixes."""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT / "data/raw/neurogolf-2026/neurogolf_utils"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(UTILS))
import neurogolf_utils as ng  # noqa: E402
from golf_equiv import score_model  # noqa: E402

BASE = ROOT / "best_solution/runs/54559655/models/task364.onnx"
OUT = ROOT / "data/processed/task364_round_probe"


def prune(model: onnx.ModelProto) -> onnx.ModelProto:
    needed = {x.name for x in model.graph.output}
    keep = []
    for node in reversed(model.graph.node):
        if any(o in needed for o in node.output):
            keep.append(node)
            needed.update(x for x in node.input if x)
    keep.reverse()
    del model.graph.node[:]
    model.graph.node.extend(keep)
    inits = [x for x in model.graph.initializer if x.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)
    del model.graph.value_info[:]
    return model


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    task = json.loads((ROOT / "data/raw/neurogolf-2026/task364.json").read_text())
    examples = task["train"] + task["test"] + task["arc-gen"]
    results = []
    for seed_rounds in (1, 2):
        for prop_kernel in (3, 5, 7):
          for prop_rounds in range(0, 6):
            model = onnx.load(BASE)
            byout = {o: n for n in model.graph.node for o in n.output}
            p2 = byout["p2"]
            p2.input[0] = "SA1" if seed_rounds == 1 else "PA2"
            p2.input[1] = "SB1" if seed_rounds == 1 else "PB2"
            add = byout["v1"]
            add.input[0] = "e0" if prop_rounds == 0 else f"SE{prop_rounds}"
            for i in range(1, prop_rounds + 1):
                pool = byout[f"PE{i}"]
                for attr in pool.attribute:
                    if attr.name == "kernel_shape":
                        del attr.ints[:]
                        attr.ints.extend([prop_kernel, prop_kernel])
                    elif attr.name == "pads":
                        r = prop_kernel // 2
                        del attr.ints[:]
                        attr.ints.extend([r, r, r, r])
            model = prune(model)
            try:
                onnx.checker.check_model(model, full_check=True)
                sess = ort.InferenceSession(ng.sanitize_model(copy.deepcopy(model)).SerializeToString())
                _, wrong, _ = ng.verify_subset(sess, examples)
            except Exception as exc:  # noqa: BLE001
                results.append({"seed_rounds": seed_rounds, "prop_kernel": prop_kernel,
                                "prop_rounds": prop_rounds,
                                "error": repr(exc)})
                continue
            row = {"seed_rounds": seed_rounds, "prop_kernel": prop_kernel,
                   "prop_rounds": prop_rounds,
                   "wrong": int(wrong), "nodes": len(model.graph.node)}
            if wrong == 0:
                path = OUT / f"task364_s{seed_rounds}_k{prop_kernel}_p{prop_rounds}.onnx"
                onnx.save(model, path)
                row.update(path=str(path), score=score_model(str(path), 364))
            results.append(row)
            print(row)
    (OUT / "metrics.json").write_text(json.dumps({"base_score": score_model(str(BASE), 364),
                                                   "results": results}, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
    main()
