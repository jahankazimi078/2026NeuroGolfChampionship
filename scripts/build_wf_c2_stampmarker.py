#!/usr/bin/env python3
"""task075 stamp-by-marker ONNX template (cluster c2).

Fixed 9x13 canvas. Columns 0-2 rows 0-2 hold a 3x3 colour "stamp"; column 3 is
a separator; columns 4-12 form a 3x3 grid of 3x3 blocks containing single `1`
markers. Output keeps columns 0-3 and, in each of the nine right-hand blocks,
places the stamp iff that block contains a `1` (else zeros).

The stamp is read dynamically from the input (constant tile MatMuls), and the
"block has a 1" test is a constant block-pool MatMul on channel 1, so the rule
generalises to any stamp colours and any marker placement.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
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
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class Result:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    if grid.shape != (9, 13):
        return None
    stamp = grid[0:3, 0:3]
    out = grid.copy()
    region = grid[:, 4:13]
    for br in range(3):
        for bc in range(3):
            blk = region[br * 3:br * 3 + 3, bc * 3:bc * 3 + 3]
            if (blk == 1).any():
                out[br * 3:br * 3 + 3, 4 + bc * 3:4 + bc * 3 + 3] = stamp
            else:
                out[br * 3:br * 3 + 3, 4 + bc * 3:4 + bc * 3 + 3] = 0
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "shapes differ"
        p = predict(i)
        if p is None or not np.array_equal(p, o):
            return "not stamp-marker rule"
    return None


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    # Extract stamp (rows 0-2, cols 0-2) from the 30x30 canvas.
    # Srow (3x30): rows 0,1,2 ; Scol (30x3): cols 0,1,2.
    Srow = np.zeros((3, HEIGHT), dtype=np.float32)
    for i in range(3):
        Srow[i, i] = 1.0
    Scol = np.zeros((WIDTH, 3), dtype=np.float32)
    for j in range(3):
        Scol[j, j] = 1.0

    # Tile a 3x3 to 9x9 (block repeat): Trow (9x3) Trow[i,j]=1 if i%3==j ; Tcol (3x9).
    Trow = np.zeros((9, 3), dtype=np.float32)
    for i in range(9):
        Trow[i, i % 3] = 1.0
    Tcol = np.zeros((3, 9), dtype=np.float32)
    for k in range(9):
        Tcol[k % 3, k] = 1.0

    # Block-pool a 9x9 region into 3x3 block sums.
    # Brow (3x9): Brow[b,r]=1 if r//3==b ; Bcol (9x3): Bcol[c,b]=1 if c//3==b.
    Brow = np.zeros((3, 9), dtype=np.float32)
    for r in range(9):
        Brow[r // 3, r] = 1.0
    Bcol = np.zeros((9, 3), dtype=np.float32)
    for c in range(9):
        Bcol[c, c // 3] = 1.0

    # Block-expand a 3x3 to 9x9 (every cell in block gets block value):
    # ERow (9x3) ERow[i,b]=1 if i//3==b ; ECol (3x9) ECol[b,k]=1 if k//3==b.
    ERow = np.zeros((9, 3), dtype=np.float32)
    for i in range(9):
        ERow[i, i // 3] = 1.0
    ECol = np.zeros((3, 9), dtype=np.float32)
    for k in range(9):
        ECol[k // 3, k] = 1.0

    # Slice region cols 4-12 from canvas: Rcol (30x9) Rcol[4+k,k]=1.
    Rcol = np.zeros((WIDTH, 9), dtype=np.float32)
    for k in range(9):
        Rcol[4 + k, k] = 1.0
    # Slice rows 0-8: Rrow (9x30).
    Rrow = np.zeros((9, HEIGHT), dtype=np.float32)
    for k in range(9):
        Rrow[k, k] = 1.0

    # Place a 9x9 marker block back into the 30x30 canvas at rows 0-8 cols 4-12.
    Prow = np.zeros((HEIGHT, 9), dtype=np.float32)   # Prow[i,j]=1 if i==j (<9)
    for j in range(9):
        Prow[j, j] = 1.0
    Pcol = np.zeros((9, WIDTH), dtype=np.float32)     # Pcol[j,k]=1 if k==j+4
    for j in range(9):
        Pcol[j, j + 4] = 1.0

    # Left-keep mask: cols 0-3 = 1 else 0.
    lmask = np.zeros((1, 1, 1, WIDTH), dtype=np.float32)
    lmask[0, 0, 0, 0:4] = 1.0

    sel1 = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel1[0, 1, 0, 0] = 1.0

    oh0 = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    oh0[0, 0, 0, 0] = 1.0

    initializers = [
        numpy_helper.from_array(oh0, name="oh0"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(Srow, name="Srow"),
        numpy_helper.from_array(Scol, name="Scol"),
        numpy_helper.from_array(Trow, name="Trow"),
        numpy_helper.from_array(Tcol, name="Tcol"),
        numpy_helper.from_array(Brow, name="Brow"),
        numpy_helper.from_array(Bcol, name="Bcol"),
        numpy_helper.from_array(ERow, name="ERow"),
        numpy_helper.from_array(ECol, name="ECol"),
        numpy_helper.from_array(Rcol, name="Rcol"),
        numpy_helper.from_array(Rrow, name="Rrow"),
        numpy_helper.from_array(Prow, name="Prow"),
        numpy_helper.from_array(Pcol, name="Pcol"),
        numpy_helper.from_array(lmask, name="lmask"),
        numpy_helper.from_array(sel1, name="sel1"),
    ]

    nodes = [
        # stamp3 = input[:, :, 0:3, 0:3]  -> (1,10,3,3)
        onnx.helper.make_node("MatMul", ["Srow", "input"], ["sr"]),       # (1,10,3,30)
        onnx.helper.make_node("MatMul", ["sr", "Scol"], ["stamp3"]),      # (1,10,3,3)
        # tiled stamp 9x9
        onnx.helper.make_node("MatMul", ["Trow", "stamp3"], ["st_r"]),    # (1,10,9,3)
        onnx.helper.make_node("MatMul", ["st_r", "Tcol"], ["stamp9"]),    # (1,10,9,9)

        # channel-1 mask m1 (1,1,30,30)
        onnx.helper.make_node("Mul", ["input", "sel1"], ["b1"]),
        onnx.helper.make_node("ReduceSum", ["b1"], ["m1"], axes=[1], keepdims=1),
        # region 9x9 of m1 (rows 0-8, cols 4-12)
        onnx.helper.make_node("MatMul", ["Rrow", "m1"], ["m1_r"]),        # (1,1,9,30)
        onnx.helper.make_node("MatMul", ["m1_r", "Rcol"], ["m1_reg"]),    # (1,1,9,9)
        # block sums (3x3)
        onnx.helper.make_node("MatMul", ["Brow", "m1_reg"], ["bs_r"]),    # (1,1,3,9)
        onnx.helper.make_node("MatMul", ["bs_r", "Bcol"], ["bsum"]),      # (1,1,3,3)
        onnx.helper.make_node("Clip", ["bsum"], ["bhas"], min=0.0, max=1.0),
        # block-expand block-has to 9x9
        onnx.helper.make_node("MatMul", ["ERow", "bhas"], ["bh_r"]),      # (1,1,9,3)
        onnx.helper.make_node("MatMul", ["bh_r", "ECol"], ["bhas9"]),     # (1,1,9,9)
        # marker one-hot: marker blocks -> tiled stamp ; empty blocks -> color 0
        onnx.helper.make_node("Mul", ["stamp9", "bhas9"], ["marker_pos"]),   # (1,10,9,9)
        onnx.helper.make_node("Sub", ["one", "bhas9"], ["nohas9"]),          # (1,1,9,9)
        onnx.helper.make_node("Mul", ["nohas9", "oh0"], ["empty9"]),         # (1,10,9,9)
        onnx.helper.make_node("Add", ["marker_pos", "empty9"], ["marker9"]),
        # place into canvas
        onnx.helper.make_node("MatMul", ["Prow", "marker9"], ["pl_r"]),   # (1,10,30,9)
        onnx.helper.make_node("MatMul", ["pl_r", "Pcol"], ["placed"]),    # (1,10,30,30)
        # left-keep (cols 0-3) from input
        onnx.helper.make_node("Mul", ["input", "lmask"], ["leftkept"]),
        onnx.helper.make_node("Add", ["leftkept", "placed"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "stamp_marker", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
    if model_path.stat().st_size > FILESIZE_LIMIT:
        raise RuntimeError("model too big")
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize failed")
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(model_path.parent / f"profile_task{task_num:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    right, wrong, _ = ng.verify_subset(session, examples)
    trace_path = session.end_profiling()
    if wrong:
        raise RuntimeError(f"{wrong} failed ({right} passed)")
    memory, params = ng.score_network(sanitized, trace_path)
    if memory is None or params is None or memory < 0 or params < 0:
        raise RuntimeError("cost failed")
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return int(memory), int(params), float(points)


def build_task(task_path: Path, model_dir: Path) -> Result:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = Result(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return Result(task=task_num, status="solved", examples=len(examples),
                  memory=memory, params=params, estimated_points=points,
                  model_path=str(model_path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "wf_c2_stampmarker")
    parser.add_argument("--task-ids", type=int, nargs="*", default=[75])
    args = parser.parse_args()

    model_dir = args.out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    task_paths = sorted(args.data_dir.glob("task*.json"))
    wanted = {f"task{t:03d}.json" for t in args.task_ids}
    task_paths = [p for p in task_paths if p.name in wanted]

    results = []
    for tp in task_paths:
        r = build_task(tp, model_dir)
        results.append(r)
        if r.status == "solved":
            print(f"task{r.task:03d} solved mem={r.memory} params={r.params} pts={r.estimated_points:.3f}")
        else:
            print(f"task{r.task:03d} {r.status}: {r.reason}")
    (args.out_dir / "metrics.json").write_text(json.dumps([asdict(r) for r in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
