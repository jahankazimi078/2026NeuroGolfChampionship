#!/usr/bin/env python3
"""Probe prefix reductions in task187's packed uint32 closure schedule."""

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

BASE = ROOT / "best_solution/runs/54559655/models/task187.onnx"
OUT = ROOT / "data/processed/task187_closure_probe"


def prune(model: onnx.ModelProto) -> onnx.ModelProto:
    out = copy.deepcopy(model)
    needed = {x.name for x in out.graph.output}
    keep = []
    for node in reversed(out.graph.node):
        if any(o in needed for o in node.output):
            keep.append(node)
            needed.update(x for x in node.input if x)
    keep.reverse()
    del out.graph.node[:]
    out.graph.node.extend(keep)
    inits = [x for x in out.graph.initializer if x.name in needed]
    del out.graph.initializer[:]
    out.graph.initializer.extend(inits)
    vis = [x for x in out.graph.value_info if x.name in needed]
    del out.graph.value_info[:]
    out.graph.value_info.extend(vis)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = onnx.load(BASE)
    task = json.loads((ROOT / "data/raw/neurogolf-2026/task187.json").read_text())
    examples = task["train"] + task["test"] + task["arc-gen"]
    vertical_states = ["safe_name_66", "safe_name_69", "safe_name_72", "safe_name_75",
                       "safe_name_78", "safe_name_81", "safe_name_84", "safe_name_87"]
    horizontal_states = ["vertical", "safe_name_91", "safe_name_94", "safe_name_97", "safe_name_100"]
    results = []
    best = None
    for vert in vertical_states:
        for horiz in horizontal_states:
            model = copy.deepcopy(base)
            # Node safe_name_88 starts the final horizontal closure from the
            # selected vertical checkpoint.
            add = next(n for n in model.graph.node if "safe_name_88" in n.output)
            add.input[1] = vert
            # safe_name_91 unions the vertical state with the carry-derived
            # horizontal seed; keep both sides on the same checkpoint.
            hseed = next(n for n in model.graph.node if "safe_name_91" in n.output)
            hseed.input[0] = vert
            final = next(n for n in model.graph.node if "safe_name_101" in n.output)
            final.input[1] = vert if horiz == "vertical" else horiz
            model = prune(model)
            try:
                onnx.checker.check_model(model, full_check=True)
                sess = ort.InferenceSession(ng.sanitize_model(copy.deepcopy(model)).SerializeToString())
                _, wrong, _ = ng.verify_subset(sess, examples)
            except Exception as exc:  # noqa: BLE001
                results.append({"vertical": vert, "horizontal": horiz, "error": repr(exc)})
                continue
            row = {"vertical": vert, "horizontal": horiz, "wrong": int(wrong),
                   "nodes": len(model.graph.node)}
            if wrong == 0:
                path = OUT / f"task187_{vert}_{horiz}.onnx"
                onnx.save(model, path)
                score = score_model(str(path), 187)
                row.update(path=str(path), score=score)
                cost = score[1] + score[2]
                if best is None or cost < best[0]:
                    best = (cost, path, row)
            results.append(row)
            print(row)
    report = {"base_score": score_model(str(BASE), 187), "best": None if best is None else best[2],
              "results": results}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"base_score": report["base_score"], "best": report["best"]}, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
    main()
