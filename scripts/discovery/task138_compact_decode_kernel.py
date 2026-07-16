#!/usr/bin/env python3
"""Replace task138's zero-padded dilated decode kernel with a cropped 1x1 Conv."""

from pathlib import Path

import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "best_solution/runs/54559655/models/task138.onnx"
OUT_DIR = ROOT / "data/processed/agent_task138_compact_decode_kernel"
OUTPUT = OUT_DIR / "task138.onnx"


def main() -> None:
    model = onnx.load(SOURCE)

    for index, init in enumerate(model.graph.initializer):
        if init.name == "collapseW26":
            old = numpy_helper.to_array(init)
            compact = old[:, :, :1, :1].copy()
            model.graph.initializer[index].CopyFrom(
                numpy_helper.from_array(compact, "collapseW26")
            )
            break
    else:
        raise RuntimeError("collapseW26 not found")

    for node in model.graph.node:
        if list(node.output) == ["color_grid_f32"]:
            del node.attribute[:]
            node.attribute.extend(
                [
                    helper.make_attribute("kernel_shape", [1, 1]),
                    helper.make_attribute("pads", [0, 0, -5, -6]),
                ]
            )
            break
    else:
        raise RuntimeError("decode Conv not found")

    # ONNX Runtime supports the same negative-end-pad crop at this model's
    # existing opset; retaining opset 12 also preserves legacy Squeeze/Pad
    # attribute forms elsewhere in the graph.
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
