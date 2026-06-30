#!/usr/bin/env python3
"""Block-grid downscale ONNX templates (two variants sharing machinery).

Rule family:
- task134 ("noise" variant): scattered noise dots of color N plus large s x s
  blocks of color B on a 3x3 meta-grid. Output = 3x3 grid with N at the meta
  positions where a block exists. B is the color with the largest 2x2-erosion
  cell count (verified margin >= 3, robust to 2x2 noise clusters), N is the
  other nonzero color.
- task170 ("key" variant): blocks of one color on an NxN meta-grid plus an
  NxN key of digit colors elsewhere. Output = the key translated to the
  origin with digits zeroed where the corresponding block is absent. Blocks
  are the per-channel 2x2 openings (key digits never survive erosion).

Both sample meta-cell presence at block-bbox-origin + (a*s, b*s) with
s = bbox_extent / meta_size computed exactly via int64 Div, applied through
dynamic one-hot sampling matrices relu(1 - (r0 + a*s - i)^2).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import numpy_helper
from onnx import TensorProto


ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402


CHANNELS = 10
HEIGHT = 30
WIDTH = 30
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)
BIG = 100.0


@dataclass
class BlockGridResult:
    task: int
    status: str
    variant: str | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def _erode2(m: np.ndarray) -> np.ndarray:
    H, W = m.shape
    e = np.zeros((H, W), int)
    e[: H - 1, : W - 1] = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    return e


def _dilate2(e: np.ndarray) -> np.ndarray:
    d = e.copy()
    d[1:, :] |= e[:-1, :]
    d[:, 1:] |= e[:, :-1]
    d[1:, 1:] |= e[:-1, :-1]
    return d


def predict_noise(g: np.ndarray, oshape: tuple[int, int]) -> np.ndarray | str:
    if oshape != (3, 3):
        return "output is not 3x3"
    ecnt = {c: int(_erode2((g == c).astype(int)).sum()) for c in range(1, 10)}
    mx = max(ecnt.values())
    block_colors = [c for c in range(1, 10) if ecnt[c] == mx and mx > 0]
    if len(block_colors) != 1:
        return f"erosion argmax not unique: {block_colors}"
    if mx - max((v for c, v in ecnt.items() if c != block_colors[0]), default=0) < 2:
        return "erosion-count margin too small for an exact one-hot"
    block = block_colors[0]
    others = [c for c in range(1, 10) if c != block and (g == c).any()]
    if len(others) != 1:
        return f"expected one noise color, got {others}"
    noise = others[0]
    op = _dilate2(_erode2((g == block).astype(int)))
    rs, cs = np.where(op == 1)
    r0, r1, c0, c1 = rs.min(), rs.max(), cs.min(), cs.max()
    if (r1 - r0 + 1) % 3 or (c1 - c0 + 1) % 3:
        return "block bbox not divisible by 3"
    sr, sc = (r1 - r0 + 1) // 3, (c1 - c0 + 1) // 3
    out = np.zeros((3, 3), int)
    for a in range(3):
        for b in range(3):
            cell = op[r0 + a * sr : r0 + (a + 1) * sr, c0 + b * sc : c0 + (b + 1) * sc]
            if cell.min() != cell.max():
                return "non-uniform meta cell"
            if op[r0 + a * sr, c0 + b * sc]:
                out[a, b] = noise
    return out


def predict_key(g: np.ndarray, oshape: tuple[int, int]) -> np.ndarray | str:
    op = np.zeros(g.shape, int)
    for c in range(1, 10):
        op |= _dilate2(_erode2((g == c).astype(int)))
    nz = (g != 0).astype(int)
    key = nz & (1 - op)
    rs, cs = np.where(key == 1)
    if len(rs) == 0:
        return "no key cells"
    kr0, kr1, kc0, kc1 = rs.min(), rs.max(), cs.min(), cs.max()
    n = kr1 - kr0 + 1
    if kc1 - kc0 + 1 != n:
        return "key not square"
    if oshape != (n, n):
        return f"output shape {oshape} != key {n}x{n}"
    kbox = g[kr0 : kr1 + 1, kc0 : kc1 + 1]
    if (kbox == 0).any():
        return "key has holes"
    rs, cs = np.where(op == 1)
    if len(rs) == 0:
        return "no blocks"
    r0, r1, c0, c1 = rs.min(), rs.max(), cs.min(), cs.max()
    if (r1 - r0 + 1) % n or (c1 - c0 + 1) % n:
        return f"block bbox not divisible by {n}"
    sr, sc = (r1 - r0 + 1) // n, (c1 - c0 + 1) // n
    if sr != sc:
        return "meta cells not square"
    out = kbox.copy()
    for a in range(n):
        for b in range(n):
            cell = op[r0 + a * sr : r0 + (a + 1) * sr, c0 + b * sc : c0 + (b + 1) * sc]
            if cell.min() != cell.max():
                return "non-uniform meta cell"
            if not op[r0 + a * sr, c0 + b * sc]:
                out[a, b] = 0
    return out


def detect_rule(examples: list[dict]) -> str | tuple[str]:
    for variant, predict in (("noise", predict_noise), ("key", predict_key)):
        ok = True
        why = ""
        for ex in examples:
            i, o = np.array(ex["input"]), np.array(ex["output"])
            pred = predict(i, o.shape)
            if isinstance(pred, str):
                ok, why = False, pred
                break
            if not np.array_equal(pred, o):
                ok, why = False, f"{variant} prediction mismatch"
                break
        if ok:
            return (variant,)
    return f"no variant matched (last: {why})"


def _common_initializers() -> list:
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    k2 = np.ones((CHANNELS, 1, 2, 2), dtype=np.float32)
    return [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(k2, name="k2"),
        numpy_helper.from_array(np.ones((1, 1, 2, 2), dtype=np.float32), name="k2_one"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]


def _bbox_nodes(prefix: str, mask: str) -> list[onnx.NodeProto]:
    """Bbox extremes of a (1,1,30,30) mask -> scalars (1,1,1,1)."""
    nodes = []
    for axis, iota, tag in ((3, "iota_r", "r"), (2, "iota_c", "c")):
        nodes += [
            onnx.helper.make_node("ReduceSum", [mask], [f"{prefix}_{tag}prof_raw"], axes=[axis], keepdims=1),
            onnx.helper.make_node("Clip", [f"{prefix}_{tag}prof_raw"], [f"{prefix}_{tag}prof"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", [f"{prefix}_{tag}prof", iota], [f"{prefix}_{tag}w"]),
            onnx.helper.make_node("ReduceMax", [f"{prefix}_{tag}w"], [f"{prefix}_{tag}1"], keepdims=1),
            onnx.helper.make_node("Sub", ["one", f"{prefix}_{tag}prof"], [f"{prefix}_{tag}inv"]),
            onnx.helper.make_node("Mul", [f"{prefix}_{tag}inv", "big"], [f"{prefix}_{tag}big"]),
            onnx.helper.make_node("Add", [f"{prefix}_{tag}w", f"{prefix}_{tag}big"], [f"{prefix}_{tag}masked"]),
            onnx.helper.make_node("ReduceMin", [f"{prefix}_{tag}masked"], [f"{prefix}_{tag}0"], keepdims=1),
        ]
    return nodes


def _stride_nodes(extent_a: str, extent_b: str, meta_f: str, meta_i: str) -> list[onnx.NodeProto]:
    """sr = extent_a / meta, sc = extent_b / meta via exact int64 division."""
    nodes = []
    for src, out in ((extent_a, "sr"), (extent_b, "sc")):
        nodes += [
            onnx.helper.make_node("Cast", [src], [f"{out}_i64_num"], to=TensorProto.INT64),
            onnx.helper.make_node("Div", [f"{out}_i64_num", meta_i], [f"{out}_i64"]),
            onnx.helper.make_node("Cast", [f"{out}_i64"], [out], to=TensorProto.FLOAT),
        ]
    _ = meta_f
    return nodes


def _sampling_nodes() -> list[onnx.NodeProto]:
    """P[a,b] = op at (bb_r0 + a*sr, bb_c0 + b*sc); needs bb_* and sr/sc."""
    return [
        onnx.helper.make_node("Mul", ["iota_r", "sr"], ["pos_a_step"]),
        onnx.helper.make_node("Add", ["pos_a_step", "bb_r0"], ["pos_a"]),
        onnx.helper.make_node("Sub", ["pos_a", "iota_c"], ["sa_diff"]),
        onnx.helper.make_node("Mul", ["sa_diff", "sa_diff"], ["sa_sq"]),
        onnx.helper.make_node("Sub", ["one", "sa_sq"], ["sa_raw"]),
        onnx.helper.make_node("Relu", ["sa_raw"], ["samp_rows"]),
        onnx.helper.make_node("Mul", ["iota_c", "sc"], ["pos_b_step"]),
        onnx.helper.make_node("Add", ["pos_b_step", "bb_c0"], ["pos_b"]),
        onnx.helper.make_node("Sub", ["pos_b", "iota_r"], ["sb_diff"]),
        onnx.helper.make_node("Mul", ["sb_diff", "sb_diff"], ["sb_sq"]),
        onnx.helper.make_node("Sub", ["one", "sb_sq"], ["sb_raw"]),
        onnx.helper.make_node("Relu", ["sb_raw"], ["samp_cols_t"]),
        onnx.helper.make_node("MatMul", ["samp_rows", "op"], ["samp_mid"]),
        onnx.helper.make_node("MatMul", ["samp_mid", "samp_cols_t"], ["presence"]),
    ]


def make_noise_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    initializers = _common_initializers() + [
        numpy_helper.from_array(np.asarray(3, dtype=np.int64), name="meta_i64"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        # Block color = channel with the largest 2x2-erosion count.
        onnx.helper.make_node("Conv", ["marked", "k2"], ["er_raw"], group=CHANNELS,
                              kernel_shape=[2, 2], pads=[0, 0, 1, 1]),
        onnx.helper.make_node("Sub", ["er_raw", "three"], ["er_m3"]),
        onnx.helper.make_node("Clip", ["er_m3"], ["eroded"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["eroded"], ["ecnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["ecnt"], ["emax"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["ecnt", "emax"], ["ed"]),
        onnx.helper.make_node("Mul", ["ed", "ed"], ["ed_sq"]),
        onnx.helper.make_node("Sub", ["one", "ed_sq"], ["fb_raw"]),
        onnx.helper.make_node("Relu", ["fb_raw"], ["flag_b"]),
        onnx.helper.make_node("ReduceSum", ["marked"], ["cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["cnt"], ["has"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["has", "flag_b"], ["flag_n"]),
        # Opening of the block channel only.
        onnx.helper.make_node("Mul", ["eroded", "flag_b"], ["er_b_sel"]),
        onnx.helper.make_node("ReduceSum", ["er_b_sel"], ["er_b"], axes=[1], keepdims=1),
        onnx.helper.make_node("Conv", ["er_b", "k2_one"], ["di_raw"],
                              kernel_shape=[2, 2], pads=[1, 1, 0, 0]),
        onnx.helper.make_node("Clip", ["di_raw"], ["op"], min=0.0, max=1.0),
    ]
    nodes += _bbox_nodes("bb", "op")
    nodes += [
        onnx.helper.make_node("Sub", ["bb_r1", "bb_r0"], ["bh_m1"]),
        onnx.helper.make_node("Add", ["bh_m1", "one"], ["bh"]),
        onnx.helper.make_node("Sub", ["bb_c1", "bb_c0"], ["bw_m1"]),
        onnx.helper.make_node("Add", ["bw_m1", "one"], ["bw"]),
    ]
    nodes += _stride_nodes("bh", "bw", "meta_f", "meta_i64")
    nodes += _sampling_nodes()
    nodes += [
        # 3x3 extent mask; noise color at present meta cells, bg elsewhere.
        onnx.helper.make_node("Sub", ["three", "iota_r"], ["rok_raw"]),
        onnx.helper.make_node("Clip", ["rok_raw"], ["row_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["three", "iota_c"], ["cok_raw"]),
        onnx.helper.make_node("Clip", ["cok_raw"], ["col_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_ok", "col_ok"], ["ext"]),
        onnx.helper.make_node("Mul", ["presence", "ext"], ["pres_ext"]),
        onnx.helper.make_node("Mul", ["pres_ext", "flag_n"], ["out_n"]),
        onnx.helper.make_node("Sub", ["ext", "pres_ext"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["out_n", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "block_grid_downscale_noise", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def make_key_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    initializers = _common_initializers()
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        # Per-channel opening -> blocks; nonzero remainder -> key.
        onnx.helper.make_node("Conv", ["marked", "k2"], ["er_raw"], group=CHANNELS,
                              kernel_shape=[2, 2], pads=[0, 0, 1, 1]),
        onnx.helper.make_node("Sub", ["er_raw", "three"], ["er_m3"]),
        onnx.helper.make_node("Clip", ["er_m3"], ["eroded"], min=0.0, max=1.0),
        onnx.helper.make_node("Conv", ["eroded", "k2"], ["di_raw"], group=CHANNELS,
                              kernel_shape=[2, 2], pads=[1, 1, 0, 0]),
        onnx.helper.make_node("Clip", ["di_raw"], ["op_c"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["op_c"], ["op_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["op_raw"], ["op"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["marked"], ["nz_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["nz_raw"], ["nz"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "op"], ["not_op"]),
        onnx.helper.make_node("Mul", ["nz", "not_op"], ["key"]),
    ]
    nodes += _bbox_nodes("kb", "key")
    nodes += _bbox_nodes("bb", "op")
    nodes += [
        # Meta size N from the key bbox; stride from the block bbox.
        onnx.helper.make_node("Sub", ["kb_r1", "kb_r0"], ["n_m1"]),
        onnx.helper.make_node("Add", ["n_m1", "one"], ["meta_n"]),
        onnx.helper.make_node("Cast", ["meta_n"], ["meta_n_i64"], to=TensorProto.INT64),
        onnx.helper.make_node("Sub", ["bb_r1", "bb_r0"], ["bh_m1"]),
        onnx.helper.make_node("Add", ["bh_m1", "one"], ["bh"]),
        onnx.helper.make_node("Sub", ["bb_c1", "bb_c0"], ["bw_m1"]),
        onnx.helper.make_node("Add", ["bw_m1", "one"], ["bw"]),
    ]
    nodes += _stride_nodes("bh", "bw", "meta_n", "meta_n_i64")
    nodes += _sampling_nodes()
    nodes += [
        # Translate the key to the origin (same pattern as the minority crop).
        onnx.helper.make_node("Mul", ["input", "key"], ["key_content"]),
        onnx.helper.make_node("Sub", ["iota_c", "iota_r"], ["ci_diff"]),
        onnx.helper.make_node("Sub", ["ci_diff", "kb_r0"], ["tr_d"]),
        onnx.helper.make_node("Mul", ["tr_d", "tr_d"], ["tr_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tr_dsq"], ["tr_raw"]),
        onnx.helper.make_node("Relu", ["tr_raw"], ["t_rows"]),
        onnx.helper.make_node("Sub", ["iota_r", "iota_c"], ["ic_diff"]),
        onnx.helper.make_node("Sub", ["ic_diff", "kb_c0"], ["tc_d"]),
        onnx.helper.make_node("Mul", ["tc_d", "tc_d"], ["tc_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tc_dsq"], ["tc_raw"]),
        onnx.helper.make_node("Relu", ["tc_raw"], ["t_cols"]),
        onnx.helper.make_node("MatMul", ["t_rows", "key_content"], ["moved_r"]),
        onnx.helper.make_node("MatMul", ["moved_r", "t_cols"], ["moved"]),
        # Gate digits by block presence inside the NxN extent.
        onnx.helper.make_node("Sub", ["meta_n", "iota_r"], ["rok_raw"]),
        onnx.helper.make_node("Clip", ["rok_raw"], ["row_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["meta_n", "iota_c"], ["cok_raw"]),
        onnx.helper.make_node("Clip", ["cok_raw"], ["col_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_ok", "col_ok"], ["ext"]),
        onnx.helper.make_node("Mul", ["presence", "ext"], ["pres_ext"]),
        onnx.helper.make_node("Mul", ["moved", "pres_ext"], ["out_key"]),
        onnx.helper.make_node("ReduceSum", ["out_key"], ["fg_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["ext", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["out_key", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "block_grid_downscale_key", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
    if model_path.stat().st_size > FILESIZE_LIMIT:
        raise RuntimeError(f"model file exceeds limit: {model_path.stat().st_size} bytes")
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize_model failed")
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(model_path.parent / f"profile_task{task_num:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    right, wrong, _ = ng.verify_subset(session, examples)
    trace_path = session.end_profiling()
    if wrong:
        raise RuntimeError(f"{wrong} examples failed ({right} passed)")
    memory, params = ng.score_network(sanitized, trace_path)
    if memory is None or params is None or memory < 0 or params < 0:
        raise RuntimeError("cost measurement failed")
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return int(memory), int(params), float(points)


def build_task(task_path: Path, model_dir: Path) -> BlockGridResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = BlockGridResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_rule(examples)
    if isinstance(detected, str):
        result.reason = detected
        return result
    (variant,) = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    maker = make_noise_model if variant == "noise" else make_key_model
    onnx.save(maker(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.variant = variant
        result.reason = str(exc)
        return result
    return BlockGridResult(
        task=task_num,
        status="solved",
        variant=variant,
        examples=len(examples),
        memory=memory,
        params=params,
        estimated_points=points,
        model_path=str(model_path),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"block_grid_downscale_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results = []
    for idx, task_path in enumerate(task_paths, 1):
        result = build_task(task_path, model_dir)
        results.append(result)
        if result.status == "solved":
            print(
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved variant={result.variant} "
                f"mem={result.memory} params={result.params} est_points={result.estimated_points:.3f}",
                flush=True,
            )
        else:
            print(f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} {result.status}: {result.reason}", flush=True)

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(result) for result in results], indent=2) + "\n")
    solved = [result for result in results if result.status == "solved"]
    summary = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "metrics_path": str(metrics_path),
        "tasks_considered": len(results),
        "tasks_solved": len(solved),
        "estimated_points": sum(result.estimated_points or 0.0 for result in solved),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
