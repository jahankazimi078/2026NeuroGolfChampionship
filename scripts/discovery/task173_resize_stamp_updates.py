#!/usr/bin/env python3
"""Repeat task173's seven stamp colors with one nearest-neighbor Resize.

The reference Unsqueezes [7] -> [7,1], Expands to [7,4], then Reshapes to
[28].  A 1-D nearest Resize by four produces the identical flattened ordering
with one output tensor.  All TopK inputs remain explicit FLOAT16 tensors.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "best_solution/runs/54559655/models/task173.onnx"
OUT_DIR = ROOT / "data/processed/agent_task173_resize_stamp_updates"
OUTPUT = OUT_DIR / "task173.onnx"


def main() -> None:
    model = onnx.load(SOURCE)

    kept_inits = [item for item in model.graph.initializer if item.name != "shM4"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([4.0], np.float32), "task173_repeat4_scale")
    )

    rewritten = []
    for node in model.graph.node:
        if list(node.output) in (["supd1"], ["supd2"]):
            continue
        if list(node.output) == ["supdf"]:
            rewritten.append(
                helper.make_node(
                    "Resize",
                    ["supd0", "", "task173_repeat4_scale"],
                    ["supdf"],
                    mode="nearest",
                    coordinate_transformation_mode="asymmetric",
                    nearest_mode="floor",
                    name="task173_repeat_stamp_updates",
                )
            )
            continue
        rewritten.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten)

    stale = {"supd1", "supd2", "supdf"}
    kept_vi = [item for item in model.graph.value_info if item.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)

    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
