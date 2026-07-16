#!/usr/bin/env python3
"""Compact task285's membership-flood seed without changing TopK dtypes.

The reference casts and reshapes all 3x45 membership flags, then multiplies by
a mask whose sole nonzero entry is local index 4.  Gather that bit before the
cast and Pad the three scalar seeds into the identical (3,1,5,9) layout.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "best_solution/runs/54559655/models/task285.onnx"
OUT_DIR = ROOT / "data/processed/agent_task285_compact_membership_seed"
OUTPUT = OUT_DIR / "task285.onnx"


def main() -> None:
    model = onnx.load(SOURCE)

    # The old one-hot seed mask is no longer needed.
    kept_initializers = [item for item in model.graph.initializer if item.name != "minit"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.asarray([3, 1, 1, 1], np.int64), "task285_seed_shape"),
            numpy_helper.from_array(
                np.asarray([0, 0, 0, 4, 0, 0, 4, 4], np.int64),
                "task285_seed_pads",
            ),
        ]
    )

    rewritten = []
    for node in model.graph.node:
        if list(node.output) == ["m0"]:
            rewritten.extend(
                [
                    helper.make_node(
                        "Gather", ["memb", "s4"], ["task285_seed_bool"], axis=1,
                        name="task285_gather_membership_seed",
                    ),
                    helper.make_node(
                        "Cast", ["task285_seed_bool"], ["task285_seed_u8"],
                        to=TensorProto.UINT8, name="task285_cast_membership_seed",
                    ),
                    helper.make_node(
                        "Reshape", ["task285_seed_u8", "task285_seed_shape"],
                        ["task285_seed_4d"], name="task285_reshape_membership_seed",
                    ),
                    helper.make_node(
                        "Pad", ["task285_seed_4d", "task285_seed_pads"], ["m0"],
                        mode="constant", name="task285_pad_membership_seed",
                    ),
                ]
            )
            continue

        rewritten.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten)

    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
