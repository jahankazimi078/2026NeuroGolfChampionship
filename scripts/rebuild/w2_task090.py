#!/usr/bin/env python3
"""Task 090 minimal rebuild (family=fill, beat cost 61418).

Rule (verified 267/267 in numpy on train+test+arc-gen): fill the UNIQUE
maximum-area all-zero axis-aligned rectangle with height>=2 and width>=2 with
color 6.  Grids are H in 2..5 rows by W in 20..30 cols, colors {0,1,5}; no area
ties occur and the winning placement is unique.  The winning width is <=8 across
all examples; we enumerate column intervals up to width 10 (264 -> 225 at cap10)
for a safe margin.

Graph (all MatMul, fully static, opset 12):
  z5      = input[:,0:1,:5,:] reshaped (5,30)  zero-cell plane (padding has all
            channels 0, so the mask is naturally bounded to the real grid)
  bsum    = B @ z5                      (10,30)   per row-band (height>=2) col sum
  bandcol = (bsum == hk)               (10,30)   1 where whole band-column is 0
  ws      = (COLP @ bandcol^T)^T       (10,NP)   zero count over each col interval
            (only COLP (NP,30) is stored; transposes are free of params)
  valid   = (ws == WID)               (10,NP)   interval fully zero in band
  marea   = where(valid, AREA, 0)     (10,NP)   candidate rectangle areas
  A       = ReduceMax(marea)          scalar    global best area
  win     = (marea==A) & valid        (10,NP)   one-hot winner (unique)
  wcol    = win @ COLP                 (10,30)   winner column coverage per band
  cov5    = (B^T @ wcol) > 0           (5,30) bool
  cov     = Pad(reshape cov5)          (1,1,30,30) bool
  output  = Where(cov, e6, input)      (1,10,30,30) float  (FREE output tensor)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task090.onnx"
TASK = 90
WCAP = 10  # max enumerated interval width (winning width <= 8 in data)

BANDS = [(r0, r1) for r0 in range(5) for r1 in range(r0 + 1, 5)]
PAIRS = [(s, e) for s in range(30) for e in range(s + 1, 30) if e - s + 1 <= WCAP]


def build():
    B = np.zeros((10, 5), np.float32)
    hk = np.zeros((10, 1), np.float32)
    for k, (r0, r1) in enumerate(BANDS):
        B[k, r0:r1 + 1] = 1.0
        hk[k, 0] = r1 - r0 + 1
    NP = len(PAIRS)
    COLP = np.zeros((NP, 30), np.float32)
    WIDc = np.zeros((NP, 1), np.float32)        # (NP,1) interval widths
    for p, (s, e) in enumerate(PAIRS):
        COLP[p, s:e + 1] = 1.0
        WIDc[p, 0] = e - s + 1
    # AREA in (NP,10) orientation: area[p,k] = hk[k]*WID[p]
    AREAc = WIDc * hk.reshape(1, 10)             # (NP,10)

    e6 = np.zeros((1, 10, 1, 1), np.float32)
    e6[0, 6, 0, 0] = 1.0

    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "sl_s"),     # ch0, row0
        numpy_helper.from_array(np.array([1, 5], np.int64), "sl_e"),     # ch1, row5
        numpy_helper.from_array(np.array([1, 2], np.int64), "sl_ax"),    # axes ch,row
        numpy_helper.from_array(np.array([5, 30], np.int64), "shp530"),
        numpy_helper.from_array(B, "B"),
        numpy_helper.from_array(hk, "hk"),
        numpy_helper.from_array(COLP, "COLP"),
        numpy_helper.from_array(WIDc, "WID"),
        numpy_helper.from_array(AREAc, "AREA"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array([1, 1, 5, 30], np.int64), "shp1530"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 25, 0], np.int64), "pads"),
        numpy_helper.from_array(e6, "e6"),
    ]

    nodes = [
        helper.make_node("Slice", ["input", "sl_s", "sl_e", "sl_ax"], ["z5_4d"]),  # (1,1,5,30)
        helper.make_node("Reshape", ["z5_4d", "shp530"], ["z5"]),                  # (5,30)
        helper.make_node("MatMul", ["B", "z5"], ["bsum"]),                         # (10,30)
        helper.make_node("Equal", ["bsum", "hk"], ["bandcol_b"]),                  # (10,30) bool
        helper.make_node("Cast", ["bandcol_b"], ["bandcol"], to=TensorProto.FLOAT),
        helper.make_node("Transpose", ["bandcol"], ["bcT"], perm=[1, 0]),          # (30,10)
        helper.make_node("MatMul", ["COLP", "bcT"], ["ws"]),                       # (NP,10)
        helper.make_node("Equal", ["ws", "WID"], ["valid_b"]),                     # (NP,10) bool
        helper.make_node("Where", ["valid_b", "AREA", "zero"], ["marea"]),         # (NP,10)
        helper.make_node("ReduceMax", ["marea"], ["A"], keepdims=1),               # (1,1)
        helper.make_node("Equal", ["marea", "A"], ["ismax_b"]),                    # (NP,10) bool
        helper.make_node("And", ["ismax_b", "valid_b"], ["win_b"]),                # (NP,10) bool
        helper.make_node("Transpose", ["win_b"], ["win_bT"], perm=[1, 0]),         # (10,NP) bool
        helper.make_node("Cast", ["win_bT"], ["winT"], to=TensorProto.FLOAT),      # (10,NP)
        helper.make_node("MatMul", ["winT", "COLP"], ["wcol"]),                    # (10,30)
        helper.make_node("Transpose", ["B"], ["Bt"], perm=[1, 0]),                 # (5,10)
        helper.make_node("MatMul", ["Bt", "wcol"], ["cov5"]),                      # (5,30)
        helper.make_node("Greater", ["cov5", "zero"], ["cov5_b"]),                 # (5,30) bool
        helper.make_node("Cast", ["cov5_b"], ["cov5_u"], to=TensorProto.UINT8),    # (5,30) u8
        helper.make_node("Reshape", ["cov5_u", "shp1530"], ["cov5_4d"]),           # (1,1,5,30)
        helper.make_node("Pad", ["cov5_4d", "pads", "u0"], ["cov_u"]),             # (1,1,30,30) u8
        helper.make_node("Cast", ["cov_u"], ["cov_b"], to=TensorProto.BOOL),       # (1,1,30,30) bool
        helper.make_node("Where", ["cov_b", "e6", "input"], ["output"]),           # (1,10,30,30)
    ]

    graph = helper.make_graph(
        nodes, "t090_maxrect_fill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
