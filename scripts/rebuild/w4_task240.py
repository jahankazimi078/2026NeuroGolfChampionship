#!/usr/bin/env python3
"""Task 240 minimal rebuild: nested-frame symmetrization on an odd sublattice.

Rule (verified 266/266 in numpy on train+test+arc-gen):
  All grids are 19x19; content lives only on the odd cells (rows/cols 1,3,..,17),
  i.e. a 9x9 sublattice. The input holds a small triangular cluster of colored
  cells anchored in one corner of the 9x9 lattice. The output is a set of nested
  square frames. For each input cell q=(R,C) on the sublattice let
      dr = min(R, 8-R), dc = min(C, 8-C),  k = min(dr, dc)   (ring index)
  with ring k spanning rows/cols k..8-k. If dr==dc the cell lights the 4 corners
  of ring k; otherwise it lights the whole perimeter (minus corners) of ring k.
  This is a fixed 0/1 propagation map M (81x81) on the flattened 9x9 sublattice,
  applied per color channel independently (per-color binary maps never collide).
  The grid is always 19x19, so output channel 0 (color 0) is just every 19x19
  cell not covered by a frame color (this includes all even cells and empty odd
  cells); cells outside 19x19 are all-zero.

Graph (opset 12). The color frame is computed on the tiny 9x9 sublattice with a
single MatMul, thresholded there to uint8, then "dilated" onto the odd cells of
a 19x19 grid with cheap Reshape+Pad (no float placement matmul). Channel 0 is
filled as 1 - (any color). Final Pad lifts 19x19 -> 30x30 uint8 free output.
  sub   = Slice(input, rows/cols 1:18:2)            (1,10,9,9)
  subm  = sub * sel        sel zeros channel 0
  a     = Reshape(subm,[10,81]); y = a @ Mt   Mt=M^T (f16)
  cbits = Reshape(y,[1,10,9,9]) > 0  -> Cast uint8  (1,10,9,9)
  d6    = Reshape(cbits,[1,10,9,1,9,1])
  d6p   = Pad(d6, after 1 on dims 3 & 5)            (1,10,9,2,9,2)
  d18   = Reshape(d6p,[1,10,18,18])                 values at (2i,2j)
  cgrid = Pad(d18, before 1 on H,W)                 (1,10,19,19) values at (2i+1,2j+1)
  anyc  = ReduceMax(cgrid, axis=1)                  (1,1,19,19) uint8
  ch0   = (1 - anyc) * oh0                          (1,10,19,19) only channel 0
  out19 = cgrid + ch0
  output= Pad(out19, after 11 on H,W)               (1,10,30,30) uint8 (FREE)
"""
import os
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task240.onnx"
TASK = 240
N = 9


def canon(R, C):
    a = min(R, N - 1 - R)
    b = min(C, N - 1 - C)
    return (min(a, b), max(a, b))


def target_of(R, C):
    dr = min(R, N - 1 - R)
    dc = min(C, N - 1 - C)
    k = min(dr, dc)
    lo, hi = k, N - 1 - k
    out = []
    if dr == dc:
        for rr in (lo, hi):
            for cc in (lo, hi):
                out.append((rr, cc))
    else:
        for cc in range(lo + 1, hi):
            out.append((lo, cc))
            out.append((hi, cc))
        for rr in range(lo + 1, hi):
            out.append((rr, lo))
            out.append((rr, hi))
    return out


def build_M2():
    """Folded operator: full 81-cell sublattice input -> 15 D4-orbit reps.
    A Gather then expands the 15 reps back to the symmetric 9x9 (81 cells)."""
    reps = sorted({canon(R, C) for R in range(N) for C in range(N)})
    ridx = {r: i for i, r in enumerate(reps)}
    M2 = np.zeros((len(reps), N * N), np.float32)
    for R in range(N):
        for C in range(N):
            q = R * N + C
            for (pr, pc) in target_of(R, C):
                M2[ridx[canon(pr, pc)], q] = 1.0
    gidx = np.array([ridx[canon(p // N, p % N)] for p in range(N * N)],
                    np.int64)
    return M2, gidx


def build_sidx():
    """For each of the 19x19 output cells, the source flat index into the 81
    sublattice (odd cells), or 81 (a zero slot) elsewhere."""
    sidx = np.full(19 * 19, 81, np.int64)
    for r in range(19):
        for c in range(19):
            if r % 2 == 1 and c % 2 == 1 and r <= 17 and c <= 17:
                sidx[r * 19 + c] = ((r - 1) // 2) * N + (c - 1) // 2
    return sidx


def build():
    M2, gidx = build_M2()
    M2t = M2.T.astype(np.float16)            # (81, 15)
    sidx = build_sidx()

    init = [
        numpy_helper.from_array(np.array(0, np.uint8), "zeru8"),
        # one Slice: channels 1:10, then odd rows/cols 1:18:2 (axes 1,2,3)
        numpy_helper.from_array(np.array([1, 1, 1], np.int64), "st"),
        numpy_helper.from_array(np.array([10, 18, 18], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array([1, 2, 2], np.int64), "sp"),
        numpy_helper.from_array(np.array([9, 81], np.int64), "shp_a"),
        numpy_helper.from_array(np.array([1, 9, 9, 9], np.int64), "shp_g"),
        numpy_helper.from_array(M2t, "M2t"),
        numpy_helper.from_array(gidx, "gidx"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero16"),
        # scatter-dilation: flatten 9x9 -> 81, append a 0 slot, Gather to 361
        numpy_helper.from_array(np.array([1, 9, 81], np.int64), "shp_flat"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 1], np.int64), "pad_flat"),
        numpy_helper.from_array(sidx, "sidx"),
        numpy_helper.from_array(np.array([1, 9, 19, 19], np.int64), "shp_19"),
        # pad 19x19 -> 30x30: after 11 on H,W
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 11, 11], np.int64), "pad_out"),
    ]
    nodes = [
        # extract the 9 color channels on the odd-cell sublattice in one Slice
        helper.make_node("Slice", ["input", "st", "en", "ax", "sp"],
                         ["sub32"]),
        helper.make_node("Cast", ["sub32"], ["sub"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["sub", "shp_a"], ["a"]),
        # fold to 15 D4-orbit reps, then Gather expands back to 81 cells
        helper.make_node("MatMul", ["a", "M2t"], ["rep"]),
        helper.make_node("Greater", ["rep", "zero16"], ["repb"]),
        helper.make_node("Gather", ["repb", "gidx"], ["cby"], axis=1),
        helper.make_node("Reshape", ["cby", "shp_g"], ["cb9"]),
        helper.make_node("Cast", ["cb9"], ["cbits"], to=TensorProto.UINT8),
        # scatter the 81 sublattice values onto the odd cells of a 19x19 grid
        helper.make_node("Reshape", ["cbits", "shp_flat"], ["flat"]),
        helper.make_node("Pad", ["flat", "pad_flat"], ["flatz"],
                         mode="constant"),
        helper.make_node("Gather", ["flatz", "sidx"], ["scat"], axis=2),
        helper.make_node("Reshape", ["scat", "shp_19"], ["cgrid"]),
        # channel 0 = 1 where no color present
        helper.make_node("ReduceMax", ["cgrid"], ["anyc"],
                         axes=[1], keepdims=1),
        helper.make_node("Equal", ["anyc", "zeru8"], ["nocb"]),
        helper.make_node("Cast", ["nocb"], ["ch0"], to=TensorProto.UINT8),
        helper.make_node("Concat", ["ch0", "cgrid"], ["out19"], axis=1),
        helper.make_node("Pad", ["out19", "pad_out"], ["output"],
                         mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t240_nested_frames",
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


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    os.makedirs(f"{ROOT}/data/processed/rebuild_w4", exist_ok=True)
    build()
    verify()
