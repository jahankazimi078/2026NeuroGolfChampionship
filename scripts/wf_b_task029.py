#!/usr/bin/env python3
"""Minimal frame-interior extraction model for task029 (fp16 intermediates).

Rule (verified on all 266 examples: 3 train + 1 test + 262 arc-gen):
Exactly one non-background color c (1-9) forms the complete hollow border of a
rectangle: all of c's cells lie on the perimeter of c's bounding box, the border
is fully filled, the interior holds no c, and h>=3, w>=3. c is selected exactly
by the defect
    defect = (total - perimeter)^2 + interior_count
             + BIG*(h<3) + BIG*(w<3) + BIG*(absent)
with perimeter = 2*(h+w)-4. The frame channel has defect 0; relu(1-defect) is an
exact channel one-hot. The output is the STRICT INTERIOR of that frame's bounding
box, grid[r0+1:r1, c0+1:c1] of shape (h-2, w-2), translated to the top-left origin.

This reuses the ring_frame_crop architecture but crops the interior (origin
r0+1,c0+1; extents h-2,w-2). All intermediate tensors are float16 (2 bytes) to
halve memory versus the float32 reference; positions <= 29 and counts/perimeters
are small, and squared defects only need to be > 0, so fp16 keeps every
comparison exact.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

CHANNELS = 10
HEIGHT = 30
WIDTH = 30
BIG_POS = 100.0
BIG = 5000.0
FP16 = onnx.TensorProto.FLOAT16


def f16(x):
    return np.asarray(x, dtype=np.float16)


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    # Declare the graph output as float16 (like the reference) so the final fp16
    # masking Mul writes straight to `output` (excluded from the memory count)
    # with no trailing Cast and no extra full-grid intermediate.
    output_info = onnx.helper.make_tensor_value_info("output", FP16, ng._GRID_SHAPE)

    initializers = [
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float16).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float16).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float16), name="iota1d"),
        numpy_helper.from_array(f16(1.0), name="one"),
        numpy_helper.from_array(f16(2.0), name="two"),
        numpy_helper.from_array(f16(4.0), name="four"),
        numpy_helper.from_array(f16(3.0), name="three"),
        numpy_helper.from_array(f16(BIG), name="big"),
    ]

    nodes = [
        # input float32 -> float16 working copy. The matmul path uses all 10
        # channels; the bbox/count work uses only colors 1-9 (a 9-channel slice),
        # which is cheaper and drops the background channel by construction.
        onnx.helper.make_node("Cast", ["input"], ["input16"], to=FP16),
        # Work over all 10 channels directly (no Slice): the background channel
        # (0) is densely present so its count is far from any rectangle perimeter,
        # making its defect huge -> it is never selected. Reusing input16 avoids a
        # separate 9-channel copy.
        # Row/col occupancy profiles + per-channel total count + presence.
        onnx.helper.make_node("ReduceSum", ["input16"], ["rowcnt"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["input16"], ["colcnt"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["rowcnt"], ["row_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("Clip", ["colcnt"], ["col_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["rowcnt"], ["cnt"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["cnt"], ["has"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "has"], ["has_inv"]),
        # Per-channel bounding box. rmin/cmin via ArgMax of the occupancy profile
        # (first occupied index); rmax/cmax via ReduceMax of position*profile.
        onnx.helper.make_node("ArgMax", ["row_prof"], ["rmin_i"], axis=2, keepdims=1),
        onnx.helper.make_node("Cast", ["rmin_i"], ["rmin"], to=FP16),
        onnx.helper.make_node("Mul", ["row_prof", "iota_r"], ["row_pos"]),
        onnx.helper.make_node("ReduceMax", ["row_pos"], ["rmax"], axes=[2], keepdims=1),
        onnx.helper.make_node("ArgMax", ["col_prof"], ["cmin_i"], axis=3, keepdims=1),
        onnx.helper.make_node("Cast", ["cmin_i"], ["cmin"], to=FP16),
        onnx.helper.make_node("Mul", ["col_prof", "iota_c"], ["col_pos"]),
        onnx.helper.make_node("ReduceMax", ["col_pos"], ["cmax"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["rmax", "rmin"], ["h_m1"]),
        onnx.helper.make_node("Add", ["h_m1", "one"], ["box_h"]),
        onnx.helper.make_node("Sub", ["cmax", "cmin"], ["w_m1"]),
        onnx.helper.make_node("Add", ["w_m1", "one"], ["box_w"]),
        # perimeter = 2*(h+w) - 4
        onnx.helper.make_node("Add", ["box_h", "box_w"], ["hw"]),
        onnx.helper.make_node("Mul", ["hw", "two"], ["two_hw"]),
        onnx.helper.make_node("Sub", ["two_hw", "four"], ["perim"]),
        onnx.helper.make_node("Sub", ["cnt", "perim"], ["tp_diff"]),
        onnx.helper.make_node("Mul", ["tp_diff", "tp_diff"], ["tp_sq"]),
        # interior cell count per channel.
        onnx.helper.make_node("Sub", ["iota_r", "rmin"], ["r_gt_raw"]),
        onnx.helper.make_node("Clip", ["r_gt_raw"], ["r_gt"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["rmax", "iota_r"], ["r_lt_raw"]),
        onnx.helper.make_node("Clip", ["r_lt_raw"], ["r_lt"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["r_gt", "r_lt"], ["row_in"]),  # (1,C,H,1)
        onnx.helper.make_node("Sub", ["iota_c", "cmin"], ["c_gt_raw"]),
        onnx.helper.make_node("Clip", ["c_gt_raw"], ["c_gt"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["cmax", "iota_c"], ["c_lt_raw"]),
        onnx.helper.make_node("Clip", ["c_lt_raw"], ["c_lt"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["c_gt", "c_lt"], ["col_in"]),  # (1,C,1,W)
        # interior_cnt = sum_{r,c} marked*row_in[r]*col_in[c], computed with only
        # one full-grid intermediate (m_rin); the column reduction collapses to
        # (1,C,1,W) before multiplying by col_in.
        onnx.helper.make_node("Mul", ["input16", "row_in"], ["m_rin"]),  # (1,C,H,W)
        onnx.helper.make_node("ReduceSum", ["m_rin"], ["m_colsum"], axes=[2], keepdims=1),  # (1,C,1,W)
        onnx.helper.make_node("Mul", ["m_colsum", "col_in"], ["m_int"]),  # (1,C,1,W)
        onnx.helper.make_node("ReduceSum", ["m_int"], ["interior_cnt"], axes=[3], keepdims=1),
        # small-box penalty: BIG if h<3 or w<3.
        onnx.helper.make_node("Sub", ["three", "box_h"], ["h_small_raw"]),
        onnx.helper.make_node("Clip", ["h_small_raw"], ["h_small"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["three", "box_w"], ["w_small_raw"]),
        onnx.helper.make_node("Clip", ["w_small_raw"], ["w_small"], min=0.0, max=1.0),
        onnx.helper.make_node("Add", ["h_small", "w_small"], ["small_sum"]),
        onnx.helper.make_node("Mul", ["small_sum", "big"], ["small_pen"]),
        onnx.helper.make_node("Mul", ["has_inv", "big"], ["absent_pen"]),
        # defect & exact channel one-hot.
        onnx.helper.make_node("Add", ["tp_sq", "interior_cnt"], ["d1"]),
        onnx.helper.make_node("Add", ["d1", "small_pen"], ["d2"]),
        onnx.helper.make_node("Add", ["d2", "absent_pen"], ["defect"]),
        onnx.helper.make_node("Sub", ["one", "defect"], ["oh_raw"]),
        onnx.helper.make_node("Relu", ["oh_raw"], ["sel_oh"]),
        # Selected channel's bbox origin and extents.
        onnx.helper.make_node("Mul", ["sel_oh", "rmin"], ["r0_g"]),
        onnx.helper.make_node("ReduceSum", ["r0_g"], ["r0"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["sel_oh", "cmin"], ["c0_g"]),
        onnx.helper.make_node("ReduceSum", ["c0_g"], ["c0"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["sel_oh", "box_h"], ["hs_g"]),
        onnx.helper.make_node("ReduceSum", ["hs_g"], ["sel_h"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["sel_oh", "box_w"], ["ws_g"]),
        onnx.helper.make_node("ReduceSum", ["ws_g"], ["sel_w"], axes=[1], keepdims=1),
        # Interior origin r0i=r0+1, c0i=c0+1 (scalars); extents hi=h-2, wi=w-2.
        onnx.helper.make_node("Add", ["r0", "one"], ["r0i"]),  # (1,1,1,1)
        onnx.helper.make_node("Add", ["c0", "one"], ["c0i"]),
        onnx.helper.make_node("Sub", ["sel_h", "two"], ["hi"]),
        onnx.helper.make_node("Sub", ["sel_w", "two"], ["wi"]),
        # Crop by Gather with cheap 1-D index vectors (no 30x30 permutations).
        # Row indices [r0i, r0i+1, ..., r0i+29] clamped to [0,29]; out-of-interior
        # rows are zeroed afterward by the extent mask.
        onnx.helper.make_node("Squeeze", ["r0i"], ["r0i_s"], axes=[0, 1, 2, 3]),  # scalar
        onnx.helper.make_node("Add", ["iota1d", "r0i_s"], ["ridx_f"]),  # (H,)
        onnx.helper.make_node("Clip", ["ridx_f"], ["ridx_c"], min=0.0, max=float(HEIGHT - 1)),
        onnx.helper.make_node("Cast", ["ridx_c"], ["ridx"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Gather", ["input16", "ridx"], ["rgathered"], axis=2),
        onnx.helper.make_node("Squeeze", ["c0i"], ["c0i_s"], axes=[0, 1, 2, 3]),
        onnx.helper.make_node("Add", ["iota1d", "c0i_s"], ["cidx_f"]),
        onnx.helper.make_node("Clip", ["cidx_f"], ["cidx_c"], min=0.0, max=float(WIDTH - 1)),
        onnx.helper.make_node("Cast", ["cidx_c"], ["cidx"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Gather", ["rgathered", "cidx"], ["cgathered"], axis=3),
        # Zero outside the hi x wi interior extent; fp16 result is the graph output.
        onnx.helper.make_node("Sub", ["hi", "iota_r"], ["row_ok_raw"]),  # (1,1,H,1)
        onnx.helper.make_node("Clip", ["row_ok_raw"], ["row_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["wi", "iota_c"], ["col_ok_raw"]),  # (1,1,1,W)
        onnx.helper.make_node("Clip", ["col_ok_raw"], ["col_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_ok", "col_ok"], ["out_mask"]),  # (1,1,H,W)
        onnx.helper.make_node("Mul", ["cgathered", "out_mask"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "frame_interior_crop", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def main() -> int:
    out_dir = ROOT / "data" / "processed" / "wf_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "task029.onnx"
    onnx.save(make_model(), model_path)
    print(f"wrote {model_path} ({model_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
