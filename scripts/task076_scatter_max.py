#!/usr/bin/env python3
"""Task076 golf: replace sentinel pad/scatter/slice with priority max-scatter."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from golf_equiv import score_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "best_solution/runs/54559655/models/task076.onnx"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/task076_scatter_priority/task076.onnx"))
    args = ap.parse_args()
    model = onnx.load(args.base)
    byout = {o: n for n in model.graph.node for o in n.output}

    # Inactive updates have value zero.  Route them to index zero and use max
    # reduction, which leaves the nonnegative base board unchanged.
    sentinel = next(x for x in model.graph.initializer if x.name == "board_sentinel_i32")
    sentinel.CopyFrom(numpy_helper.from_array(np.asarray(0, dtype=np.int32),
                                              name="board_sentinel_i32"))
    # Priority 1..15 makes max-reduction reproduce ScatterElements' last-write
    # behavior even when multiple active updates target the same cell.
    priority = (16 * np.arange(1, 16, dtype=np.uint8)).reshape(3, 5)
    model.graph.initializer.extend([
        numpy_helper.from_array(priority, name="scatter_priority_u8"),
        numpy_helper.from_array(np.asarray(225, dtype=np.int32), name="board_limit_i32"),
        numpy_helper.from_array(np.asarray(226, dtype=np.int32), name="board_mod_i32"),
        numpy_helper.from_array(np.asarray(16, dtype=np.uint8), name="scatter_mod_u8"),
    ])
    scatter = byout["cm_scatter226"]
    scatter.input[0] = "board_code_flat"
    scatter.attribute.extend([onnx.helper.make_attribute("reduction", "max")])
    # Guard the former sentinel index 225, encode active writes with priority,
    # then decode the selected color modulo 16 after max-scatter.
    # Reference indices address a 226-cell buffer, so negative indices wrap
    # modulo 226 before the sentinel cell 225 is discarded.
    normalized = onnx.helper.make_node("Mod", ["selected_safe_indices", "board_mod_i32"],
                                       ["selected_indices_mod226"], fmod=0)
    valid = onnx.helper.make_node("Less", ["selected_indices_mod226", "board_limit_i32"],
                                  ["selected_index_valid"])
    valid_sel = onnx.helper.make_node("And", ["selected_hidden", "selected_index_valid"],
                                      ["selected_hidden_valid"])
    byout["hidden_indices"].input[0] = "selected_hidden_valid"
    byout["hidden_indices"].input[1] = "selected_indices_mod226"
    encoded = onnx.helper.make_node("Add", ["source_hidden_colors", "scatter_priority_u8"],
                                    ["source_hidden_encoded"])
    update = byout["hidden_update_code"]
    update.input[0] = "selected_hidden_valid"
    update.input[1] = "source_hidden_encoded"
    decoded = onnx.helper.make_node("Mod", ["cm_scatter226", "scatter_mod_u8"],
                                    ["cm_flat_priority"])
    reshape = byout["cm"]
    reshape.input[0] = "cm_flat_priority"
    remove = {"board_base226", "cm_flat225"}
    nodes = []
    for n in model.graph.node:
        if any(o in remove for o in n.output):
            continue
        if "hidden_indices" in n.output:
            nodes.extend([normalized, valid, valid_sel])
        if "hidden_update_code" in n.output:
            nodes.append(encoded)
        nodes.append(n)
        if "cm_scatter226" in n.output:
            nodes.append(decoded)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for n in model.graph.node for name in n.input if name}
    inits = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    del model.graph.value_info[:]
    model.graph.value_info.extend(inferred.graph.value_info)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out)
    bs = score_model(args.base, 76)
    cs = score_model(str(out), 76)
    result = {"base": args.base, "candidate": str(out), "base_score": bs,
              "candidate_score": cs, "saved_cost": bs[1] + bs[2] - cs[1] - cs[2],
              "gain": cs[3] - bs[3]}
    (out.parent / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
    main()
