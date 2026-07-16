#!/usr/bin/env python3
"""Share task285's invariant membership seed across its three candidates.

The center WLUT offset is zero.  Since ``a`` and ``acol`` are the position and
value selected from the same TopK entry, the center membership test is always
true: g[a] == acol.  Therefore every candidate starts from the same one-hot
5x9 seed.  Pool it once at batch size one and let the following multiplication
with the (3,1,5,9) membership mask broadcast it across candidates.
"""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "best_solution/runs/54559655/models/task285.onnx"
OUT_DIR = ROOT / "data/processed/agent_task285_shared_membership_seed"
OUTPUT = OUT_DIR / "task285.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rewritten = []

    for node in model.graph.node:
        if list(node.output) == ["m0"]:
            continue
        if list(node.output) == ["p1"]:
            node.input[0] = "minit"
        rewritten.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten)

    # Remove stale charged shapes for the deleted three-lane seed and for p1,
    # whose actual batch dimension is now one.  Preserve legacy TopK metadata.
    stale = {"m0", "p1"}
    kept = [item for item in model.graph.value_info if item.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)

    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
