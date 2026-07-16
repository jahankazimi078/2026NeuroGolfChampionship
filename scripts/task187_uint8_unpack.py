#!/usr/bin/env python3
"""Task187 golf: unpack packed enclosure bits directly into UINT8 lanes."""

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
    ap.add_argument("--base", default=str(ROOT / "best_solution/runs/54559655/models/task187.onnx"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/task187_uint8_unpack/task187.onnx"))
    args = ap.parse_args()
    model = onnx.load(args.base)

    # safe_name_19 used to contain [1,2,...,128] masks.  Reuse its eight
    # parameter slots as right-shift amounts [0,...,7].
    shifts = next(x for x in model.graph.initializer if x.name == "safe_name_19")
    shifts.CopyFrom(numpy_helper.from_array(np.arange(8, dtype=np.uint8).reshape(1, 1, 1, 8),
                                            name="safe_name_19"))
    model.graph.initializer.append(numpy_helper.from_array(np.asarray(1, dtype=np.uint8),
                                                            name="unpack_one_u8"))

    by_output = {o: n for n in model.graph.node for o in n.output}
    # Byte -> eight shifted lanes, then retain the low bit in each lane.
    for byte, shifted, normalized in (
        ("safe_name_104", "safe_name_108", "safe_name_112"),
        ("safe_name_105", "safe_name_109", "safe_name_113"),
        ("safe_name_106", "safe_name_110", "safe_name_114"),
    ):
        first = by_output[shifted]
        first.op_type = "BitShift"
        del first.input[:]
        first.input.extend([byte, "safe_name_19"])
        del first.attribute[:]
        first.attribute.extend([onnx.helper.make_attribute("direction", "RIGHT")])
        second = by_output[normalized]
        second.op_type = "BitwiseAnd"
        del second.input[:]
        second.input.extend([shifted, "unpack_one_u8"])
        del second.attribute[:]

    concat = by_output["safe_name_116"]
    # The fourth byte contains only bit 24 in its low bit, hence is already 0/1.
    del concat.input[:]
    concat.input.extend(["safe_name_112", "safe_name_113", "safe_name_114", "safe_name_107"])
    concat.output[0] = "safe_name_117"
    # Remove the old fourth-byte Greater and BOOL->UINT8 Cast.
    remove_outputs = {"safe_name_115", "safe_name_117"}
    kept = []
    for node in model.graph.node:
        if node is concat:
            kept.append(node)
        elif any(o in remove_outputs for o in node.output):
            continue
        else:
            kept.append(node)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    used_inputs = {name for node in model.graph.node for name in node.input if name}
    kept_inits = [init for init in model.graph.initializer if init.name in used_inputs]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)

    # Refresh inferred intermediates instead of retaining stale BOOL declarations.
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    del model.graph.value_info[:]
    model.graph.value_info.extend(inferred.graph.value_info)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out)
    base_score = score_model(args.base, 187)
    cand_score = score_model(str(out), 187)
    result = {
        "base": args.base,
        "candidate": str(out),
        "base_score": base_score,
        "candidate_score": cand_score,
        "saved_cost": base_score[1] + base_score[2] - cand_score[1] - cand_score[2],
        "gain": cand_score[3] - base_score[3],
    }
    (out.parent / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
    main()
