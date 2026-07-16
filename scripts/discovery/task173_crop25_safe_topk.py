#!/usr/bin/env python3
"""Run task173 on its true 25x25 maximum while keeping TopK on FLOAT16.

All supplied/generated task inputs are at most 25x25.  The reference works on a
30x30 flat grid and casts all 900 labels to float16 for TopK.  Crop the label
decode directly to 25x25, translate every flat neighbor/stamp offset from stride
30 to stride 25, retain the explicit float16 TopK boundary, and pad the final
uint8 index grid back to 30x30 with the existing sentinel value 10.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "best_solution/runs/54559655/models/task173.onnx"
OUT_DIR = ROOT / "data/processed/agent_task173_crop25_safe_topk"
OUTPUT = OUT_DIR / "task173.onnx"


SCALAR_OFFSETS = {
    "o_u": -25,
    "o_d": -600,   # +25 modulo 625
    "o_l": -1,
    "o_r": -624,   # +1 modulo 625
    "o_ul": -26,
    "o_dr": -599,  # +26 modulo 625
    "o_ph": -623,  # +2 modulo 625
    "o_pv": -575,  # +50 modulo 625
    "o_px": -573,  # +52 modulo 625
}

LUT25 = np.asarray(
    [
        [0, 0, 0, 0],
        [-26, -24, -601, -599],
        [-25, -600, -1, -624],
        [-1, -624, -1, -624],
        [-25, -600, -25, -600],
    ],
    dtype=np.int32,
)


def replace_initializer(model: onnx.ModelProto, name: str, value: np.ndarray) -> None:
    for index, item in enumerate(model.graph.initializer):
        if item.name == name:
            model.graph.initializer[index].CopyFrom(numpy_helper.from_array(value, name))
            return
    raise KeyError(name)


def main() -> None:
    model = onnx.load(SOURCE)

    replace_initializer(model, "sh900", np.asarray([625], np.int64))
    replace_initializer(model, "sh4d", np.asarray([1, 1, 25, 25], np.int64))
    replace_initializer(model, "LUT", LUT25)
    for name, value in SCALAR_OFFSETS.items():
        replace_initializer(model, name, np.asarray(value, np.int32))
    model.graph.initializer.append(
        numpy_helper.from_array(
            np.asarray([0, 0, 0, 0, 0, 0, 5, 5], np.int64),
            "task173_pad25_to30",
        )
    )

    rewritten = []
    for node in model.graph.node:
        if list(node.output) == ["labf"]:
            # Negative end-padding crops the 1x1 Conv result to 25x25 without
            # materializing a separate Slice tensor.
            node.attribute.extend([helper.make_attribute("pads", [0, 0, -5, -5])])

        if list(node.output) == ["oidx"]:
            rewritten.append(
                helper.make_node(
                    "Pad",
                    ["out4", "task173_pad25_to30", "u10"],
                    ["task173_out30"],
                    mode="constant",
                    name="task173_pad_work_grid",
                )
            )
            node.input[0] = "task173_out30"

        rewritten.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten)

    changed = {"labf", "g4", "gf", "gs", "outflat", "out4"}
    kept = [item for item in model.graph.value_info if item.name not in changed]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)

    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
