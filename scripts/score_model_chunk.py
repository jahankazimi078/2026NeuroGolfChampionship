#!/usr/bin/env python3
"""Run one official-validation chunk in a fresh ORT process."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import onnx
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data/raw/neurogolf-2026/neurogolf_utils"))

from golf_equiv import load_task  # noqa: E402
from validation_core import validate_examples  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test", "arc-gen"), required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--profile-prefix")
    args = parser.parse_args()

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if args.profile_prefix:
        options.enable_profiling = True
        options.profile_file_prefix = args.profile_prefix
    session = ort.InferenceSession(onnx.load(args.model).SerializeToString(), options)
    examples = load_task(args.task).get(args.split, [])
    selected = examples[args.start : args.start + args.count]
    counts = validate_examples(session, selected).to_dict()
    profile_path = session.end_profiling() if args.profile_prefix else None
    print(json.dumps({"counts": counts, "profile_path": profile_path}))


if __name__ == "__main__":
    main()
