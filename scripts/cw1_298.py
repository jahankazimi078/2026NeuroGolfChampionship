#!/usr/bin/env python3
"""Conv-free, opset-10 model for task298 (concentric-ring period-3 recolor).

Rule (numpy-verified 0/267): input is concentric square rings centered in an
n x n grid (n in {6,8}) at the top-left of the padded 30x30 grid. Ring index
d(r,c)=min(r,c,n-1-r,n-1-c). Ring colors repeat with period 3 in d. Output
recolors each ring so out_color[ring d] = in_color[ring (d-1) mod 3].

Implementation: argmax(input) -> single-channel color index grid; flatten to
(900,). A baked source-index map srcmap[pos] = flat index of a representative
pixel of ring (d-1)%3 lets a single opset-10 Gather perform the whole recolor:
out_flat = Gather(idx_flat, srcmap). n (6 vs 8) is detected statically: any
nonzero color at row/col index >= 6 implies n=8 (robust because at most one of
the three period colors is ever background). srcmap and the n x n keep-mask are
selected between baked n=6 / n=8 constants by the detector. All logic runs on the
1-channel flat grid (~900 elems) so there are no 10-channel float intermediates
and no Conv feature maps; the 10-channel output is built free at the final node.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

FP16 = onnx.TensorProto.FLOAT16
I64 = onnx.TensorProto.INT64
N = 30


def src_map(n: int) -> np.ndarray:
    m = np.zeros(N * N, dtype=np.int64)
    for r in range(N):
        for c in range(N):
            if r < n and c < n:
                d = min(r, c, n - 1 - r, n - 1 - c)
                ds = (d - 1) % 3
                m[r * N + c] = ds * N + ds
    return m


def off_map(n: int) -> np.ndarray:
    # 0 inside the n x n region, -100 outside. Added to the recolored color so
    # outside cells become negative and match no channel in the final Equal.
    mk = np.full((N, N), -100.0, dtype=np.float16)
    mk[:n, :n] = 0.0
    return mk.reshape(1, 1, N, N)


def outer_mask() -> np.ndarray:
    # 1 where row>=6 or col>=6 (a nonzero here means n=8).
    mk = np.zeros((N, N), dtype=np.float16)
    mk[6:, :] = 1
    mk[:, 6:] = 1
    return mk.reshape(1, 1, N, N)


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", onnx.TensorProto.BOOL, ng._GRID_SHAPE)

    initializers = [
        numpy_helper.from_array(src_map(6).astype(np.int32), name="map6"),
        numpy_helper.from_array(src_map(8).astype(np.int32), name="map8"),
        numpy_helper.from_array(off_map(6), name="off6"),
        numpy_helper.from_array(off_map(8), name="off8"),
        numpy_helper.from_array(outer_mask(), name="outer"),
        numpy_helper.from_array(np.array([1, N * N], dtype=np.int64), name="flat_shape"),
        numpy_helper.from_array(np.arange(10, dtype=np.int32).reshape(1, 10, 1, 1), name="arange10"),
    ]

    nodes = [
        # Single-channel color index grid (1,1,30,30). ArgMax over the one-hot
        # channels; the int64 result is immediately downcast to fp16 so only this
        # one 1-channel int64 tensor (not a 10-channel float map) is charged.
        onnx.helper.make_node("ArgMax", ["input"], ["idx_i"], axis=1, keepdims=1),
        onnx.helper.make_node("Cast", ["idx_i"], ["idx"], to=FP16),

        # n-detector: any nonzero color at row/col >= 6 -> n=8.
        onnx.helper.make_node("Clip", ["idx"], ["nz"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["nz", "outer"], ["nz_outer"]),
        onnx.helper.make_node("ReduceSum", ["nz_outer"], ["outer_cnt"], keepdims=0),
        onnx.helper.make_node("Clip", ["outer_cnt"], ["n8_f"], min=0.0, max=1.0),  # scalar {0,1}
        onnx.helper.make_node("Cast", ["n8_f"], ["n8_b"], to=onnx.TensorProto.BOOL),

        # Select baked source-index map and outside-offset map for the detected n.
        onnx.helper.make_node("Where", ["n8_b", "map8", "map6"], ["srcmap"]),
        onnx.helper.make_node("Where", ["n8_b", "off8", "off6"], ["off"]),

        # Flatten the color index grid to (1,900) and recolor via a single Gather:
        # recolored_flat[pos] = idx_flat[srcmap[pos]].
        onnx.helper.make_node("Reshape", ["idx", "flat_shape"], ["idx_flat"]),  # (1,900)
        onnx.helper.make_node("Gather", ["idx_flat", "srcmap"], ["recolored_flat"], axis=1),  # (1,900)
        onnx.helper.make_node("Reshape", ["recolored_flat", "grid_shape"], ["recolored"]),  # (1,1,30,30)
        # Outside the n x n region subtract 100 -> negative -> matches no channel.
        onnx.helper.make_node("Add", ["recolored", "off"], ["out_idx_f"]),  # fp16 (1,1,30,30)
        onnx.helper.make_node("Cast", ["out_idx_f"], ["out_idx"], to=onnx.TensorProto.INT32),

        # 10-channel one-hot, written straight to the (bool) graph output (free).
        # The harness reads (output > 0), so a bool one-hot is exact.
        onnx.helper.make_node("Equal", ["out_idx", "arange10"], ["output"]),  # (1,10,30,30)
    ]

    initializers.append(
        numpy_helper.from_array(np.array([1, 1, N, N], dtype=np.int64), name="grid_shape")
    )

    graph = onnx.helper.make_graph(nodes, "ring_period3_recolor", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def main() -> int:
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("cw1_lib", str(ROOT / "scripts" / "cw1_lib.py"))
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)

    out_dir = ROOT / "data" / "processed" / "campaign_w1_b" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "task298.onnx"
    onnx.save(make_model(), str(path))

    ex = json.load(open(ROOT / "data" / "raw" / "neurogolf-2026" / "task298.json"))
    mem, params, wrong = lib.cost_and_verify(str(path), ex)
    cost = mem + params
    print(f"mem={mem} params={params} cost={cost} wrong={wrong}")
    if wrong == 0 and cost < 14912:
        print(f"KEEP: 14912 -> {cost}")
    else:
        path.unlink(missing_ok=True)
        print(f"DROP (wrong={wrong}, cost={cost}); model not emitted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
