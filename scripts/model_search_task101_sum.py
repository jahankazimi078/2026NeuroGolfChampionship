#!/usr/bin/env python3
"""Flatten two single-use float Add chains in the current task101 model.

This is deliberately task-specific: the expected source hash and graph motifs are
checked before mutation so the builder cannot silently rewrite another lineage.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import onnx
import onnxruntime as ort
from onnx import shape_inference


EXPECTED_SOURCE_SHA256 = (
    "0bae2ccf8820078052fefbd3e1265bb9d7b669640f99e5113a174407e5e25877"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    actual_hash = sha256(args.source)
    if actual_hash != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(
            f"unexpected task101 source hash: {actual_hash}; "
            f"expected {EXPECTED_SOURCE_SHA256}"
        )

    model = onnx.load(args.source)
    nodes_by_output = {
        output: node
        for node in model.graph.node
        for output in node.output
        if output
    }
    expected = {
        "ed": ("Add", ["dE", "ec"]),
        "eg": ("Add", ["ed", "M"]),
        "ef": ("Add", ["dF", "ee"]),
        "eh": ("Add", ["ef", "N"]),
    }
    for output, (op_type, inputs) in expected.items():
        node = nodes_by_output.get(output)
        if node is None or node.op_type != op_type or list(node.input) != inputs:
            raise RuntimeError(
                f"task101 motif mismatch at {output}: "
                f"{None if node is None else (node.op_type, list(node.input))}"
            )

    replacements = {
        "eg": ["dE", "ec", "M"],
        "eh": ["dF", "ee", "N"],
    }
    for output, inputs in replacements.items():
        node = nodes_by_output[output]
        node.op_type = "Sum"
        del node.input[:]
        node.input.extend(inputs)

    removed_outputs = {"ed", "ef"}
    kept_nodes = [
        node
        for node in model.graph.node
        if not any(output in removed_outputs for output in node.output)
    ]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)
    kept_value_info = [
        value for value in model.graph.value_info if value.name not in removed_outputs
    ]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_value_info)

    onnx.checker.check_model(model, full_check=True)
    shape_inference.infer_shapes(model, strict_mode=True)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    ort.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.destination)
    print(f"wrote {args.destination}")
    print(f"source_sha256={actual_hash}")
    print(f"candidate_sha256={sha256(args.destination)}")
    print("change=flatten ed->eg and ef->eh Add chains into variadic Sum")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
