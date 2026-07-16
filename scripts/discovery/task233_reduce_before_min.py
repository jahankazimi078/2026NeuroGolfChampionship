#!/usr/bin/env python3
"""Move task233's binary clamp after the spatial reductions.

For a nonnegative uint8 tensor, min(max(x), 1) == max(min(x, 1)).  The
published task233 graph clamps its full 30x30 masked label map before reducing
it along rows and columns.  Clamping the two length-30 reduced vectors instead
preserves the function and avoids the 900-byte intermediate.
"""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "best_solution/runs/54559655/models/task233.onnx"
OUT_DIR = ROOT / "data/processed/agent_task233_reduce_before_min"
OUTPUT = OUT_DIR / "task233.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rewritten = []

    for node in model.graph.node:
        outputs = list(node.output)

        # Delete the full-grid Min(masked_labels, 1) -> safe_name_75.
        if node.op_type == "Min" and outputs == ["safe_name_75"]:
            continue

        if node.op_type == "ReduceMax" and outputs == ["safe_name_76"]:
            raw = "task233_col_presence_raw"
            node.input[0] = "safe_name_74"
            node.output[0] = raw
            rewritten.append(node)
            rewritten.append(
                helper.make_node(
                    "Min", [raw, "safe_name_42"], ["safe_name_76"],
                    name="task233_clamp_col_presence",
                )
            )
            continue

        if node.op_type == "ReduceMax" and outputs == ["safe_name_78"]:
            raw = "task233_row_presence_raw"
            node.input[0] = "safe_name_74"
            node.output[0] = raw
            rewritten.append(node)
            rewritten.append(
                helper.make_node(
                    "Min", [raw, "safe_name_42"], ["safe_name_78"],
                    name="task233_clamp_row_presence",
                )
            )
            continue

        rewritten.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    # The source carries explicit value_info for every tensor.  Remove only
    # the deleted clamp's entry; some legacy TopK outputs need their supplied
    # value_info because this opset's shape inference does not recover them.
    kept_value_info = [
        item for item in model.graph.value_info if item.name != "safe_name_75"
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
