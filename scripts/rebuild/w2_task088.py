#!/usr/bin/env python3
"""Task 088 minimal rebuild (family=crop). Target: beat current cost 69818.

Rule (verified 267/267 in numpy on train+test+arc-gen): the input has exactly
two nonzero colors.  The MARKER color appears exactly 4 times -- the four
corners of an axis-aligned rectangle.  The SHAPE color fills part of the
interior.  Output = the STRICT interior of the marker rectangle (excluding the
rows/cols that contain markers), compacted to the top-left; every shape cell is
recolored to the marker color, the remaining interior cells stay background, and
the pad region (outside the interior box) is empty.

The harness one-hots the output grid: inside the interior box channel 0 fires
for background cells and `marker` for shape cells; outside the box every channel
is 0.  So we paint BOTH the marker channel and channel 0.

Graph (opset 12).  Everything is derived from the one-hot input by a fixed op
sequence -- no per-example constants:

  counts   = ReduceSum(input,[0,2,3])                (10,)  color histogram
  marker   = (counts == 4)                           (10,)  marker channel sel
  shape    = (counts>0) & !marker & (ch!=0)          (10,)  shape channel sel
  midx     = ArgMax(marker); sidx = ArgMax(shape)           the two color indices
  markermap= Gather(input, midx, axis=1)             [1,30,30] 1 at marker cells
  shapemap = Gather(input, sidx, axis=1)             [1,30,30] 1 at shape cells
  rowind/colind = ReduceSum(markermap)>0             (30,)  rows/cols w/ a marker
  rsel/csel = (cumsum(ind)==1) & !ind                (30,)  strict-interior rows/cols
  Pr[k,i]  = rsel[i] & (cumsum(rsel)[i]-1 == k)      [30,30] compaction matrix
  Pc[k,i]  = csel[i] & (cumsum(csel)[i]-1 == k)      [30,30]
  crop     = (Pr @ shapemap @ Pc^T) > 0             [30,30] shape, top-left
  box      = (iota<sum(rsel)) outer (iota<sum(csel)) [30,30] interior-box mask
  bgfire   = box & !crop                            [30,30] background cells in box
  planes3  = [bgfire, crop, zeros]                  [1,3,30,30]
  pick     = 2 - 2*onehot0 - marker  (int64)         (10,)  ch0->0, midx->1, else->2
  output   = Gather(planes3, pick, axis=1)          [1,10,30,30] (FREE)

fp16 is used for the 30x30 matmul tensors and the (1,3,30,30) plane stack; the
Gather maps and the final Gather make the only large tensor the free output.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task088.onnx"
TASK = 88
F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT
I64 = TensorProto.INT64


def build():
    notbg = np.ones((10,), np.float32)
    notbg[0] = 0.0
    iotaR = np.arange(30, dtype=np.float32)              # (30,)
    iotaC = np.arange(30, dtype=np.float32).reshape(30, 1)
    onehot0 = np.zeros((10,), np.float32)
    onehot0[0] = 1.0

    init = [
        numpy_helper.from_array(np.array(4.0, np.float32), "four"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(notbg, "notbg"),
        numpy_helper.from_array(onehot0, "oh0"),
        numpy_helper.from_array(iotaR, "iotaR"),
        numpy_helper.from_array(iotaC, "iotaC"),
        numpy_helper.from_array(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1),
                                "iotaRows4"),
        numpy_helper.from_array(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30),
                                "iotaCols4"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
        numpy_helper.from_array(np.zeros((1, 1, 30, 30), np.float16), "zplane"),
    ]

    nodes = [
        # ---- color histogram & channel selectors --------------------------
        helper.make_node("ReduceSum", ["input"], ["counts"],
                         axes=[0, 2, 3], keepdims=0),                  # (10,)
        helper.make_node("Equal", ["counts", "four"], ["markb"]),
        helper.make_node("Cast", ["markb"], ["marker"], to=F32),       # (10,)
        helper.make_node("Greater", ["counts", "zero"], ["nzb"]),
        helper.make_node("Cast", ["nzb"], ["nonzero"], to=F32),
        helper.make_node("Sub", ["one", "marker"], ["notmark"]),
        helper.make_node("Mul", ["nonzero", "notmark"], ["sh0"]),
        helper.make_node("Mul", ["sh0", "notbg"], ["shape"]),          # (10,)
        helper.make_node("ArgMax", ["marker"], ["midx"], axis=0, keepdims=0),
        helper.make_node("ArgMax", ["shape"], ["sidx"], axis=0, keepdims=1),  # (1,)
        # ---- shape map via channel Gather; marker row/col sums directly ---
        helper.make_node("Gather", ["input", "sidx"], ["shapemap"], axis=1),   # (1,1,30,30)
        helper.make_node("ReduceSum", ["input"], ["rsumall"], axes=[3], keepdims=0),  # (1,10,30)
        helper.make_node("ReduceSum", ["input"], ["csumall"], axes=[2], keepdims=0),  # (1,10,30)
        helper.make_node("Gather", ["rsumall", "midx"], ["rowsum2"], axis=1),  # (1,30)
        helper.make_node("Gather", ["csumall", "midx"], ["colsum2"], axis=1),  # (1,30)
        helper.make_node("Reshape", ["rowsum2", "shp30"], ["rowsum"]),         # (30,)
        helper.make_node("Reshape", ["colsum2", "shp30"], ["colsum"]),         # (30,)
        helper.make_node("Greater", ["rowsum", "zero"], ["ribb"]),
        helper.make_node("Cast", ["ribb"], ["rowind"], to=F32),
        helper.make_node("Greater", ["colsum", "zero"], ["cibb"]),
        helper.make_node("Cast", ["cibb"], ["colind"], to=F32),
        helper.make_node("CumSum", ["rowind", "ax0"], ["rcum"]),
        helper.make_node("CumSum", ["colind", "ax0"], ["ccum"]),
        helper.make_node("Equal", ["rcum", "one"], ["rin1"]),
        helper.make_node("Equal", ["ccum", "one"], ["cin1"]),
        helper.make_node("Cast", ["rin1"], ["rin1f"], to=F32),
        helper.make_node("Cast", ["cin1"], ["cin1f"], to=F32),
        helper.make_node("Sub", ["one", "rowind"], ["norow"]),
        helper.make_node("Sub", ["one", "colind"], ["nocol"]),
        helper.make_node("Mul", ["rin1f", "norow"], ["rsel"]),         # (30,)
        helper.make_node("Mul", ["cin1f", "nocol"], ["csel"]),         # (30,)
        # ---- compaction matrices: rank of selected rows/cols, masked to -1
        # for non-selected.  rank_masked = rsel*cumsum(rsel) - 1
        #   selected row -> its 0-based rank;  non-selected -> -1 (matches no k)
        helper.make_node("CumSum", ["rsel", "ax0"], ["rcs"]),
        helper.make_node("CumSum", ["csel", "ax0"], ["ccs"]),
        helper.make_node("Mul", ["rsel", "rcs"], ["rrm"]),
        helper.make_node("Mul", ["csel", "ccs"], ["ccm"]),
        helper.make_node("Sub", ["rrm", "one"], ["rrank"]),            # (30,)
        helper.make_node("Sub", ["ccm", "one"], ["crank"]),            # (30,)
        # iotaC is (30,1); broadcasting rank(30,) -> [k,i] for Pr, [i,k] for PcT
        helper.make_node("Equal", ["rrank", "iotaC"], ["rrk"]),        # (30,30) bool [k,i]
        helper.make_node("Reshape", ["crank", "shp30x1"], ["crankc"]),  # (30,1)
        helper.make_node("Equal", ["crankc", "iotaR"], ["crkT"]),      # (30,30) bool [i,k]
        helper.make_node("Cast", ["rrk"], ["Pr16"], to=F16),           # (30,30) f16
        helper.make_node("Cast", ["crkT"], ["PcT16"], to=F16),         # (30,30) f16 = Pc^T
        # ---- reposition: crop = (Pr @ shapemap @ Pc^T) > 0 (fp16) ---------
        helper.make_node("Cast", ["shapemap"], ["sm16"], to=F16),      # (1,1,30,30) f16
        helper.make_node("MatMul", ["Pr16", "sm16"], ["t16"]),         # (1,1,30,30) f16
        # permutation matmuls of a 0/1 plane -> crop is already exactly 0/1 in f16
        helper.make_node("MatMul", ["t16", "PcT16"], ["crp"]),         # (1,1,30,30) f16
        # ---- interior-box mask = (iota<nr) outer (iota<nc), built in 4D ---
        helper.make_node("ReduceSum", ["rsel"], ["nr"], axes=[0], keepdims=1),
        helper.make_node("ReduceSum", ["csel"], ["nc"], axes=[0], keepdims=1),
        helper.make_node("Less", ["iotaRows4", "nr"], ["rowfb"]),      # (1,1,30,1) bool
        helper.make_node("Less", ["iotaCols4", "nc"], ["colfb"]),      # (1,1,1,30) bool
        helper.make_node("Cast", ["rowfb"], ["rowf"], to=F16),         # (1,1,30,1)
        helper.make_node("Cast", ["colfb"], ["colf"], to=F16),         # (1,1,1,30)
        helper.make_node("Mul", ["rowf", "colf"], ["box4"]),           # (1,1,30,30) f16
        # ---- background cells in box = box - crop (crop subset of box) -----
        helper.make_node("Sub", ["box4", "crp"], ["bgp"]),             # (1,1,30,30) f16
        # ---- planes = [bgfire, crop, zeros] (1,3,30,30) -------------------
        helper.make_node("Concat", ["bgp", "crp", "zplane"], ["planes"], axis=1),  # (1,3,30,30)
        # ---- pick = 2 - 2*onehot0 - marker  (int64) -----------------------
        helper.make_node("Mul", ["oh0", "two"], ["oh0x2"]),
        helper.make_node("Sub", ["two", "oh0x2"], ["p0"]),
        helper.make_node("Sub", ["p0", "marker"], ["pickf"]),          # (10,) f32
        helper.make_node("Cast", ["pickf"], ["pick"], to=I64),
        # ---- output = Gather(planes, pick, axis=1) (FREE) -----------------
        helper.make_node("Gather", ["planes", "pick"], ["output"], axis=1),
    ]

    init += [
        numpy_helper.from_array(np.array([30, 1], np.int64), "shp30x1"),
        numpy_helper.from_array(np.array([30], np.int64), "shp30"),
        numpy_helper.from_array(np.array([1, 1, 30, 30], np.int64), "shp1131"),
    ]

    graph = helper.make_graph(
        nodes, "t088_crop",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16,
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
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
