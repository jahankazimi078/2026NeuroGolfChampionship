from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data/raw/neurogolf-2026/neurogolf_utils"))
import neurogolf_utils as U  # noqa: E402
from candidate_registry import tensor_safety  # noqa: E402
from validation_core import (  # noqa: E402
    FULL_SHAPE,
    expected_tensor,
    full_outputs_equal,
    onehot_grid,
    threshold_full_output,
)


class FullTensorOracleTests(unittest.TestCase):
    @classmethod
    def session(cls, task: int) -> ort.InferenceSession:
        path = ROOT / f"best_solution/runs/54746975/models/task{task:03d}.onnx"
        model = U.sanitize_model(onnx.load(path))
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        return ort.InferenceSession(model.SerializeToString(), options)

    @staticmethod
    def example(task: int) -> dict:
        path = ROOT / f"data/raw/neurogolf-2026/task{task:03d}.json"
        return json.loads(path.read_text())["train"][0]

    def test_rejects_argmax_or_non_full_shape(self):
        self.assertRaises(ValueError, threshold_full_output, np.zeros((30, 30)))
        self.assertFalse(full_outputs_equal(np.zeros(FULL_SHAPE), np.zeros((1, 1, 30, 30))))

    def test_task001_shape_expansion_checks_beyond_input_crop(self):
        example = self.example(1)
        raw = self.session(1).run(["output"], {"input": onehot_grid(example["input"])})[0]
        expected = expected_tensor(example)
        self.assertTrue(np.array_equal(threshold_full_output(raw), expected))
        corrupted = threshold_full_output(raw).copy()
        positions = np.argwhere(expected[0, :, 3:, :])
        self.assertGreater(len(positions), 0)
        channel, row, col = positions[0]
        corrupted[0, channel, row + 3, col] = False
        self.assertFalse(full_outputs_equal(corrupted, expected))

    def test_task138_checks_padding_beyond_input_and_output(self):
        example = self.example(138)
        raw = self.session(138).run(["output"], {"input": onehot_grid(example["input"])})[0]
        expected = expected_tensor(example)
        self.assertTrue(np.array_equal(threshold_full_output(raw), expected))
        corrupted = threshold_full_output(raw).copy()
        corrupted[0, 0, 29, 29] = True
        self.assertFalse(full_outputs_equal(corrupted, expected))

    def test_official_oversize_inventory_is_preserved(self):
        skipped = {}
        for task in range(1, 401):
            path = ROOT / f"data/raw/neurogolf-2026/task{task:03d}.json"
            data = json.loads(path.read_text())
            count = 0
            for split in ("train", "test", "arc-gen"):
                for example in data[split]:
                    dimensions = [
                        len(example["input"]), len(example["input"][0]),
                        len(example["output"]), len(example["output"][0]),
                    ]
                    count += int(max(dimensions) > 30)
            if count:
                skipped[task] = count
        self.assertEqual(skipped, {21: 189, 55: 2, 80: 35, 184: 97, 202: 37, 366: 11})
        self.assertEqual(sum(skipped.values()), 371)

    def test_topk_uint8_is_explicitly_rejected(self):
        x = helper.make_tensor_value_info("input", TensorProto.UINT8, [1, 1, 4])
        values = helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 1, 1])
        indices = helper.make_tensor_value_info("indices", TensorProto.INT64, [1, 1, 1])
        k = numpy_helper.from_array(np.array([1], dtype=np.int64), name="k")
        graph = helper.make_graph(
            [helper.make_node("TopK", ["input", "k"], ["output", "indices"], axis=2)],
            "topk_uint8_rejection", [x], [values, indices], [k],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task001.onnx"
            onnx.save(model, path)
            static_ok, runtime_ok, reason = tensor_safety(path)
        self.assertFalse(static_ok)
        self.assertFalse(runtime_ok)
        self.assertEqual(reason, "unsupported_runtime:TopK|UINT8")


if __name__ == "__main__":
    unittest.main()
