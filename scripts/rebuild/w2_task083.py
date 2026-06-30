#!/usr/bin/env python3
"""Task 83 minimal rebuild: 2x2 symmetric mirror tiling.

Rule (verified 266/266 in numpy): every input is a fixed 3x4 grid; the output is
a fixed 6x8 grid formed by mirror-tiling the input 2x2:
    [ X        flipH(X) ]
    [ flipV(X) flip180(X) ]
i.e. out[r,c] = in[ rowidx[r], colidx[c] ] with
    rowidx = [0,1,2,2,1,0]      (axis-2 / rows)
    colidx = [0,1,2,3,3,2,1,0]  (axis-3 / cols)
This is a pure index gather of the one-hot input -- no per-pixel arithmetic.

Output semantics: the harness thresholds output>0.0 and compares the full
(1,10,30,30) one-hot.  Inside the 6x8 region exactly one channel is 1 per cell
(including channel 0 for background colour-0 cells); outside it all channels are
0.  Gathering the one-hot input and zero-padding to 30x30 reproduces this
exactly, so a bool output suffices (output tensor is FREE).

Graph (opset 12), cost = mem 1320 + params ~40:
  s   = Slice(input, 0:3 axis2, 0:4 axis3)      (1,10,3,4) f32  480 B
  sb  = Cast(s -> bool)                          (1,10,3,4) bool 120 B
  g1  = Gather(sb, rowidx, axis=2)               (1,10,6,4) bool 240 B
  g2  = Gather(g1, colidx, axis=3)               (1,10,6,8) bool 480 B
  out = Pad(g2, [0,0,0,0, 0,0,24,22], 0)         (1,10,30,30) bool  (FREE)
bool/uint8 chosen so each intermediate is 1 byte/element instead of 4.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task083.onnx"
TASK = 83

ROWIDX = [0, 1, 2, 2, 1, 0]
COLIDX = [0, 1, 2, 3, 3, 2, 1, 0]


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "sst"),
        numpy_helper.from_array(np.array([3, 4], np.int64), "sen"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "sax"),
        numpy_helper.from_array(np.array(ROWIDX, np.int64), "rowidx"),
        numpy_helper.from_array(np.array(COLIDX, np.int64), "colidx"),
        # Pad on (N,C,H,W): pads = [b0,b1,b2,b3, e0,e1,e2,e3]
        # keep N,C,top,left=0; bottom = 30-6 = 24; right = 30-8 = 22
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 22], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sst", "sen", "sax"], ["s"]),
        helper.make_node("Cast", ["s"], ["sb"], to=TensorProto.UINT8),
        helper.make_node("Gather", ["sb", "rowidx"], ["g1"], axis=2),
        helper.make_node("Gather", ["g1", "colidx"], ["g2"], axis=3),
        helper.make_node("Pad", ["g2", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t083_mirror_tile",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK:03d}.json"))
    bad = tot = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            gi = np.array(ex["input"])
            go = np.array(ex["output"])
            pred = gi[np.ix_(ROWIDX, COLIDX)]
            tot += 1
            if not np.array_equal(pred, go):
                bad += 1
    print(f"numpy: {tot - bad}/{tot} exact")
    return bad == 0


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    assert verify_numpy(), "numpy rule failed"
    build()
    verify()
