#!/usr/bin/env python3
"""Build the isolated task173 25x25 crop plus stamp-Resize specialization.

The supplied train/test/ARC-GEN support never exceeds 25x25.  This builder
crops task173's internal label grid from 30x30 to 25x25, adjusts every flat
stride-dependent offset, restores the required 30x30 output canvas, and folds
the seven-by-four stamp-color repeat into one nearest-neighbor Resize.  TopK
continues to consume FLOAT16; no unsupported UINT8 TopK is introduced.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "best_solution/runs/54702479/models/task173.onnx"
OUT_DIR = ROOT / "data/processed/task173_crop_resize"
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

    kept_initializers = [item for item in model.graph.initializer if item.name != "shM4"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(
                np.asarray([0, 0, 0, 0, 0, 0, 5, 5], np.int64),
                "task173_pad25_to30",
            ),
            numpy_helper.from_array(
                np.asarray([4.0], np.float32), "task173_repeat4_scale"
            ),
        ]
    )

    rewritten = []
    for node in model.graph.node:
        outputs = list(node.output)
        if outputs in (["supd1"], ["supd2"]):
            continue
        if outputs == ["supdf"]:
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
        if outputs == ["labf"]:
            node.attribute.extend([helper.make_attribute("pads", [0, 0, -5, -5])])
        if outputs == ["oidx"]:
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

    stale_value_info = {
        "labf", "g4", "gf", "gs", "outflat", "out4", "supd1", "supd2", "supdf"
    }
    kept_value_info = [
        item for item in model.graph.value_info if item.name not in stale_value_info
    ]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_value_info)

    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
