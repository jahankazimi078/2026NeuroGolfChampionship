#!/usr/bin/env python3
"""task124: vertical/diagonal pattern continuation (conv-free, opset-10).

Rule (verified 0/267 wrong in numpy):
Every example has a single non-background color whose first H rows form a pattern
that is doubly-periodic: row r == shift(row r-p, dc) for a small (p, dc) with
p in {1,2,3}, dc in {0,1,2}. The 10-row output extends that pattern:
    out[r, c] = g[r % p, c - (r // p) * dc]   (0 if column out of range)
where g is the H-row input padded to 10 rows.

Construction in the color-index domain:
- Slice input to the top 10x10 region, ArgMax over channels -> index grid g (10x10).
- For each of 6 candidate (p,dc) pairs (priority order
  [(1,0),(1,1),(2,0),(2,1),(2,2),(3,0)]), the closed-form output is a FIXED gather
  of g: cand_k = gflat[idx_k] where gflat is g flattened with a trailing zero
  sentinel (length 101) and idx_k a baked length-100 index vector (out-of-range
  columns point at the sentinel -> 0).
- Selection: the correct pair is the FIRST in priority order whose candidate equals
  the input on every row that has any nonzero cell. badcount_k = #mismatching cells
  on nonzero-input rows; score_k = badcount_k*BIG + k; argmin picks the lowest-index
  consistent pair. One-hot of that argmin weights the candidate gather-index, and a
  final single Gather produces the chosen output index grid.

Final output: 10-channel one-hot at top-left 10x10, zeros elsewhere, declared int32
('output' tensor is free). Built via Equal(idx, arange(10)) at the very end.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"))
import neurogolf_utils as ng  # noqa: E402

W = 10
H = 8  # input occupies at most 8 rows; the index grid is HxW = 80 cells
NC = H * W  # 80
PAIRS = [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0)]
BIG = 16  # bad>=1 -> score>=16 > max pair index 5


def gather_idx(p, dc):
    # map each of the 100 output cells (10x10) to a flat index into the 80-cell
    # HxW input grid; out-of-range columns point at the sentinel slot NC -> zero.
    idx = np.full(100, NC, dtype=np.int64)
    for r in range(10):
        sr = r % p                 # source row (<=2, always < H)
        cs = (r // p) * dc
        for c in range(W):
            src = c - cs
            if 0 <= src < W:
                idx[r * W + c] = sr * W + src
    return idx


def make_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, 10, 30, 30])

    IDX = np.stack([gather_idx(p, dc) for (p, dc) in PAIRS]).astype(np.int32)  # (6,100)

    # candidate consistency is checked on the first NC=80 output cells (rows 0..H-1),
    # which coincide with the input grid. IDXc = candidate gather indices restricted
    # to those cells (6,NC). cell2row maps each of the NC cells to its input row.
    IDXc = IDX[:, :NC].astype(np.int32)          # (6,80)
    cell2row = (np.arange(NC) // W).astype(np.int32)  # (80,) values 0..H-1

    inits = [
        numpy_helper.from_array(np.array([0, 0], dtype=np.int64), name="s00"),
        numpy_helper.from_array(np.array([H, W], dtype=np.int64), name="sHW"),
        numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="ax23"),
        numpy_helper.from_array(IDX, name="IDX"),                       # (6,100) i64
        numpy_helper.from_array(IDXc, name="IDXc"),                     # (6,NC) i64
        numpy_helper.from_array(cell2row, name="cell2row"),            # (NC,) i64
        numpy_helper.from_array(np.array([0], dtype=np.int32), name="zero1_i32"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), name="m1"),
        numpy_helper.from_array(np.array([1, NC], dtype=np.int64), name="sh1_NC"),
        numpy_helper.from_array(np.arange(6, dtype=np.int32), name="kbias"),  # (6,)
        numpy_helper.from_array(np.array(BIG, dtype=np.int32), name="big"),
        numpy_helper.from_array(np.arange(10, dtype=np.int32).reshape(1, 10, 1, 1), name="arange10"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="one1_i64"),
        numpy_helper.from_array(np.array([1, 1, 10, 10], dtype=np.int64), name="sh1_1_10_10"),
    ]

    nodes = [
        # ---- color-index grid g (1,H,W) int32 from the top HxW one-hot region ----
        helper.make_node("Slice", ["input", "s00", "sHW", "ax23"], ["region"]),    # (1,10,H,W) f32
        helper.make_node("ArgMax", ["region"], ["g_i64"], axis=1, keepdims=0),     # (1,H,W) i64
        helper.make_node("Cast", ["g_i64"], ["g"], to=TensorProto.INT32),          # (1,H,W) i32
        helper.make_node("Reshape", ["g", "sh1_NC"], ["g100"]),                     # (1,NC) i32
        helper.make_node("Reshape", ["g", "m1"], ["gflat0"]),                        # (NC,) i32
        helper.make_node("Concat", ["gflat0", "zero1_i32"], ["gflat"], axis=0),      # (NC+1,) i32
        # ---- 6 candidate outputs restricted to the NC overlap cells (6,NC) ----
        helper.make_node("Gather", ["gflat", "IDXc"], ["candc"], axis=0),            # (6,NC) i32
        # ---- per-output-row nonzero mask -> per-cell (1,NC) bool ----
        helper.make_node("ReduceMax", ["g"], ["rowmax"], axes=[2], keepdims=0),      # (1,H) i32
        helper.make_node("Greater", ["rowmax", "zero1_i32"], ["rownz_b"]),           # (1,H) bool
        helper.make_node("Reshape", ["rownz_b", "m1"], ["rownz_flat"]),              # (H,) bool
        helper.make_node("Gather", ["rownz_flat", "cell2row"], ["cellmask0"], axis=0),  # (NC,) bool
        helper.make_node("Reshape", ["cellmask0", "sh1_NC"], ["cellmask"]),          # (1,NC) bool
        # ---- mismatch on nonzero cells; bool until one int cast ----
        helper.make_node("Equal", ["candc", "g100"], ["eq_b"]),                       # (6,NC) bool
        helper.make_node("Not", ["eq_b"], ["neq_b"]),                                 # (6,NC) bool
        helper.make_node("And", ["neq_b", "cellmask"], ["mism_b"]),                   # (6,NC) bool
        helper.make_node("Cast", ["mism_b"], ["mism"], to=TensorProto.INT32),         # (6,NC) i32
        helper.make_node("ReduceSum", ["mism"], ["bad6"], axes=[1], keepdims=0),     # (6,) i32
        # ---- score = bad*BIG + k ; argmin -> chosen pair index ----
        helper.make_node("Mul", ["bad6", "big"], ["badbig"]),                          # (6,) i32
        helper.make_node("Add", ["badbig", "kbias"], ["score"]),                       # (6,) i32
        helper.make_node("ArgMin", ["score"], ["kbest"], axis=0, keepdims=0),          # scalar i64
        # ---- select chosen candidate's gather-index row; one final Gather ----
        helper.make_node("Reshape", ["kbest", "one1_i64"], ["kbest1"]),                # (1,)
        helper.make_node("Gather", ["IDX", "kbest1"], ["idx_sel0"], axis=0),           # (1,100) i64
        helper.make_node("Reshape", ["idx_sel0", "m1"], ["idx_sel"]),                  # (100,) i64
        helper.make_node("Gather", ["gflat", "idx_sel"], ["out_flat"], axis=0),        # (100,) i32
        helper.make_node("Reshape", ["out_flat", "sh1_1_10_10"], ["out_idx10"]),       # (1,1,10,10) i32
        # ---- one-hot over channels at 10x10, then fp16 zero-pad to 30x30 output ----
        helper.make_node("Equal", ["out_idx10", "arange10"], ["oh10_b"]),              # (1,10,10,10) bool
        helper.make_node("Cast", ["oh10_b"], ["oh10"], to=TensorProto.FLOAT16),        # (1,10,10,10) f16
        helper.make_node("Pad", ["oh10"], ["output"], mode="constant",
                         pads=[0, 0, 0, 0, 0, 0, 20, 20], value=0.0),
    ]

    graph = helper.make_graph(nodes, "task124_continue", [input_info], [output_info], inits)
    return helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def main():
    import importlib.util, json
    out_dir = ROOT / "data" / "processed" / "campaign_w1_b" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "data" / "processed" / "campaign_w1_b" / "task124_tmp.onnx"
    onnx.save(make_model(), tmp)
    spec = importlib.util.spec_from_file_location("cw1_lib", str(ROOT / "scripts" / "cw1_lib.py"))
    lib = importlib.util.module_from_spec(spec); spec.loader.exec_module(lib)
    ex = json.load(open(ROOT / "data" / "raw" / "neurogolf-2026" / "task124.json"))
    mem, params, wrong = lib.cost_and_verify(str(tmp), ex)
    cost = (mem or 0) + (params or 0)
    print(f"mem={mem} params={params} cost={cost} wrong={wrong} (beat 8765)")
    final = out_dir / "task124.onnx"
    if wrong == 0 and mem is not None and cost < 8765:
        onnx.save(make_model(), final)
        print(f"WIN -> {final}")
    else:
        if final.exists():
            final.unlink()
        print("not a win; left no file")


if __name__ == "__main__":
    main()
