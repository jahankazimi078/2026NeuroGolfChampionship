#!/usr/bin/env python3
"""Task367 golf: collapse nonnegative detector sums to Max/ReduceMax."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from golf_equiv import score_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "best_solution/runs/54559655/models/task367.onnx"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/task367_max_fusion/task367.onnx"))
    args = ap.parse_args()
    model = onnx.load(args.base)
    byout = {o: n for n in model.graph.node for o in n.output}

    # v_col only feeds a positivity union.  ReduceMax over the four detector
    # channels is equivalent to their 1x1 sum for that purpose.
    col = byout["v_col"]
    col.op_type = "ReduceMax"
    del col.input[:]
    col.input.extend(["v_main", "en1"])  # existing INT64 [1] doubles as axes input
    del col.attribute[:]
    col.attribute.extend([onnx.helper.make_attribute("keepdims", 1)])

    # All three fields are nonnegative UINT8.  Their magnitude is discarded by
    # MaxPool -> Min(..., v_z), so positive sum and positive max are identical.
    union = byout["v_a2"]
    union.op_type = "Max"
    del union.input[:]
    union.input.extend(["v_col", "v_s1h", "v_s1v"])
    del union.attribute[:]
    # Remove the first Add and the now-unused Wcol initializer.
    nodes = [n for n in model.graph.node if "v_a1" not in n.output]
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
    bs = score_model(args.base, 367)
    cs = score_model(str(out), 367)
    result = {"base": args.base, "candidate": str(out), "base_score": bs,
              "candidate_score": cs, "saved_cost": bs[1] + bs[2] - cs[1] - cs[2],
              "gain": cs[3] - bs[3]}
    (out.parent / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
    main()
