#!/usr/bin/env python3
"""Count task191's 5x5 binary motif in fp16, then cast only the scalar."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "best_solution/runs/54559655/models/task191.onnx"
OUT_DIR = ROOT / "data/processed/agent_task191_fp16_motif_count"
OUTPUT = OUT_DIR / "task191.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rewritten = []

    for node in model.graph.node:
        if list(node.output) == ["motif_i32_sum"]:
            node.output[0] = "task191_motif_f16_sum"
            for attr in node.attribute:
                if attr.name == "to":
                    attr.i = TensorProto.FLOAT16
                    break
            rewritten.append(node)
            continue

        if list(node.output) == ["total_motif_i32"]:
            node.input[0] = "task191_motif_f16_sum"
            node.output[0] = "task191_total_motif_f16"
            rewritten.append(node)
            rewritten.append(
                helper.make_node(
                    "Cast",
                    ["task191_total_motif_f16"],
                    ["total_motif_i32"],
                    to=TensorProto.INT32,
                    name="task191_cast_motif_total",
                )
            )
            continue

        rewritten.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten)

    stale = {"motif_i32_sum", "total_motif_i32"}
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
