#!/usr/bin/env python3
"""Reduce BOOL before widening it to INT8/UINT8.

For order-preserving ReduceMax/ReduceMin paths, these graphs currently widen a
full Boolean tensor and only then reduce it. Opset 20 supports Boolean
reductions directly, so the equivalent cheaper order is::

    BOOL --Reduce--> BOOL --Cast--> original integer dtype

The transformation is deliberately limited to a Cast with exactly one reduce
consumer. It does not touch the documented aggressive-floor tasks.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper, version_converter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS = (124, 157, 178, 319, 341, 343, 363)


def promoted_models() -> Path:
    metadata = json.loads((ROOT / "best_solution/metadata.json").read_text())
    return ROOT / "best_solution/runs" / str(metadata["submission_ref"]) / "models"


def default_opset(model: onnx.ModelProto) -> int:
    return next(item.version for item in model.opset_import if item.domain in ("", "ai.onnx"))


def value_types(model: onnx.ModelProto) -> dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    values = list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    return {value.name: value.type.tensor_type.elem_type for value in values}


def convert(task: int, source: Path, destination: Path) -> tuple[int, int]:
    model = onnx.load(source)
    if default_opset(model) < 20:
        model = version_converter.convert_version(model, 20)
    types = value_types(model)
    graph = model.graph
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)

    replacements: dict[int, tuple[onnx.NodeProto, onnx.NodeProto]] = {}
    skipped: set[int] = set()
    for cast in graph.node:
        if cast.op_type != "Cast" or types.get(cast.input[0]) != TensorProto.BOOL:
            continue
        users = consumers.get(cast.output[0], [])
        if len(users) != 1 or users[0].op_type not in {"ReduceMax", "ReduceMin"}:
            continue
        reduce = users[0]
        if not reduce.input or reduce.input[0] != cast.output[0]:
            continue
        replacements[id(reduce)] = (cast, reduce)
        skipped.add(id(cast))

    nodes: list[onnx.NodeProto] = []
    for node in graph.node:
        if id(node) in skipped:
            continue
        replacement = replacements.get(id(node))
        if replacement is None:
            nodes.append(copy.deepcopy(node))
            continue
        cast, reduce = replacement
        reduced_bool = f"{reduce.output[0]}__bool"
        new_reduce = copy.deepcopy(reduce)
        new_reduce.input[0] = cast.input[0]
        new_reduce.output[0] = reduced_bool
        nodes.append(new_reduce)
        cast_to = next(helper.get_attribute_value(attr) for attr in cast.attribute if attr.name == "to")
        nodes.append(helper.make_node(
            "Cast", [reduced_bool], [reduce.output[0]],
            name=f"{reduce.name or reduce.output[0]}__post_cast", to=cast_to,
        ))

    if not replacements:
        raise RuntimeError(f"task{task:03d}: no eligible Boolean reduction")
    del graph.node[:]
    graph.node.extend(nodes)
    # The ONNX version converter represents legacy axes/split attributes as
    # Constant node outputs.  The scorer charges those INT64 tensors by bytes;
    # equivalent initializers are charged only by element count and avoid
    # erasing the reduction saving.
    folded_nodes: list[onnx.NodeProto] = []
    for node in graph.node:
        value = next((attr for attr in node.attribute if attr.name == "value"), None)
        if node.op_type == "Constant" and len(node.output) == 1 and value and value.HasField("t"):
            tensor = copy.deepcopy(value.t)
            tensor.name = node.output[0]
            graph.initializer.append(tensor)
        else:
            folded_nodes.append(node)
    del graph.node[:]
    graph.node.extend(folded_nodes)
    del graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, destination)
    return len(replacements), default_opset(model)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, nargs="*", default=list(DEFAULT_TASKS))
    parser.add_argument(
        "--out-dir", type=Path,
        default=ROOT / "data/processed/family_bool_reduce_pushdown_20260714/models",
    )
    args = parser.parse_args()
    base = promoted_models()
    for task in args.tasks:
        output = args.out_dir / f"task{task:03d}.onnx"
        count, opset = convert(task, base / output.name, output)
        print(f"task{task:03d}: pushed {count} Boolean reduction(s), opset={opset}, {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
