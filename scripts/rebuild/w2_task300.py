#!/usr/bin/env python3
"""Task 300 minimal rebuild: bbox-crop of the most-frequent color.

Rule (verified 267/267 in numpy): let `win` be the most-frequent NONZERO color
(no count ties in any example).  Output = the bounding-box crop of the cells of
color `win`, with every non-`win` cell inside that box set to color 0 (so the
output is a one-hot where channel `win` fires at winner cells and channel 0 fires
at the rest of the box).  Output size varies up to 4x3.

Graph (opset 12) -- everything tiny, output is a FREE bool tensor:
  winhot9 = Equal(Slice(ReduceSum(input,[2,3]),1:10), ReduceMax(..))  (1,9,1,1)
  winhot10 = Concat([0, winhot9]) cast fp32                           (1,10,1,1)
  wm = Conv(input, winhot10 as 1x1 runtime weight)  -> winner mask    (1,1,30,30)
  rowocc/colocc = ReduceMax(wm) over W / H                            (1,1,30,1)/(1,1,1,30)
  Sr(1,1,K,30) = (rank(crow)==i)&rowocc ; Sc(1,1,30,K) likewise (top-down)
  cw = Sr @ wm @ Sc  -> winner one-hot moved to top-left              (1,1,K,K)
  H=ReduceSum(rowocc), W=ReduceSum(colocc) ; boxmask=(iK<H)x(iK<W)    (1,1,K,K)
  winval = ReduceSum(winhot9 * [1..9])  cast uint8                    ()
  M = Where(cw>0.5, winval, Where(boxmask, 0, 201))  uint8           (1,1,K,K)
  Mp = Pad(M, ..., 201)                                               (1,1,30,30)
  output = Equal(Mp, [0..9] (1,10,1,1) uint8)                         (1,10,30,30) bool
Channel c fires iff Mp==c: c=0 at box background, c=win at winner, sentinel 201
outside box matches nothing -> exact one-hot, all <=0 outside the output grid.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task300.onnx"
TASK = 300
K = 6  # max output dim (true max 4x3; margin for hidden examples)


def build():
    rk = np.arange(1, K + 1, dtype=np.float32)          # ranks 1..K
    iK = np.arange(K, dtype=np.float32)                 # 0..K-1
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "c1"),
        numpy_helper.from_array(np.array([10], np.int64), "c10"),
        numpy_helper.from_array(np.zeros((1, 1, 1, 1), np.float32), "z11"),
        numpy_helper.from_array(np.arange(1, 10, dtype=np.float32)
                                .reshape(1, 9, 1, 1), "cval9"),
        numpy_helper.from_array(rk.reshape(1, 1, K, 1), "rkr"),    # (1,1,K,1)
        numpy_helper.from_array(rk.reshape(1, 1, 1, K), "rkc"),    # (1,1,1,K)
        numpy_helper.from_array(iK.reshape(1, 1, K, 1), "iKr"),    # (1,1,K,1)
        numpy_helper.from_array(iK.reshape(1, 1, 1, K), "iKc"),    # (1,1,1,K)
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array([1, 1, 1, 30], np.int64), "rs_row"),
        numpy_helper.from_array(np.array([1, 1, 30, 1], np.int64), "rs_col"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(201, np.uint8), "sent"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 30 - K, 30 - K],
                                         np.int64), "pads"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8)
                                .reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # ---- winner color one-hot over channels 1..9 ----
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[2, 3], keepdims=1),               # (1,10,1,1)
        helper.make_node("Slice", ["cnt", "c1", "c10", "c1"], ["cnt9"]),  # (1,9,1,1)
        helper.make_node("ReduceMax", ["cnt9"], ["mx"], axes=[1],
                         keepdims=1),                            # (1,1,1,1)
        helper.make_node("Equal", ["cnt9", "mx"], ["wh9b"]),     # (1,9,1,1) bool
        helper.make_node("Cast", ["wh9b"], ["wh9"], to=TensorProto.FLOAT),
        helper.make_node("Concat", ["z11", "wh9"], ["wh10"], axis=1),  # (1,10,1,1)
        # winner color value (scalar)
        helper.make_node("Mul", ["wh9", "cval9"], ["wv9"]),     # (1,9,1,1)
        helper.make_node("ReduceSum", ["wv9"], ["wvf"], axes=[1, 2, 3],
                         keepdims=0),                            # ()
        helper.make_node("Cast", ["wvf"], ["winval"], to=TensorProto.UINT8),
        # ---- winner mask via 1x1 conv with runtime weight ----
        helper.make_node("Conv", ["input", "wh10"], ["wm"]),    # (1,1,30,30)
        # ---- row/col occupancy of the winner mask ----
        helper.make_node("ReduceMax", ["wm"], ["rowocc"], axes=[3],
                         keepdims=1),                            # (1,1,30,1)
        helper.make_node("ReduceMax", ["wm"], ["colocc"], axes=[2],
                         keepdims=1),                            # (1,1,1,30)
        helper.make_node("CumSum", ["rowocc", "ax2"], ["crow"]),       # (1,1,30,1)
        helper.make_node("CumSum", ["colocc", "ax3"], ["ccol"]),       # (1,1,1,30)
        # Sr (1,1,K,30): (rkr == crow^T) & rowocc
        helper.make_node("Reshape", ["crow", "rs_row"], ["crowT"]),    # (1,1,1,30)
        helper.make_node("Reshape", ["rowocc", "rs_row"], ["roccT"]),  # (1,1,1,30)
        helper.make_node("Equal", ["rkr", "crowT"], ["Sr_b"]),         # (1,1,K,30)
        helper.make_node("Cast", ["Sr_b"], ["Sr0"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["Sr0", "roccT"], ["Sr"]),             # (1,1,K,30)
        # Sc (1,1,30,K): (ccol^T == rkc) & colocc
        helper.make_node("Reshape", ["ccol", "rs_col"], ["ccolT"]),    # (1,1,30,1)
        helper.make_node("Reshape", ["colocc", "rs_col"], ["coccT"]),  # (1,1,30,1)
        helper.make_node("Equal", ["ccolT", "rkc"], ["Sc_b"]),         # (1,1,30,K)
        helper.make_node("Cast", ["Sc_b"], ["Sc0"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["Sc0", "coccT"], ["Sc"]),             # (1,1,30,K)
        # crop winner mask to top-left:  cw = Sr @ wm @ Sc  -> (1,1,K,K)
        helper.make_node("MatMul", ["Sr", "wm"], ["t1"]),       # (1,1,K,30)
        helper.make_node("MatMul", ["t1", "Sc"], ["cw"]),       # (1,1,K,K)
        # ---- box mask (1,1,K,K) ----
        helper.make_node("ReduceSum", ["rowocc"], ["Hsz"], axes=[2, 3],
                         keepdims=1),                            # (1,1,1,1)
        helper.make_node("ReduceSum", ["colocc"], ["Wsz"], axes=[2, 3],
                         keepdims=1),                            # (1,1,1,1)
        helper.make_node("Less", ["iKr", "Hsz"], ["rin"]),      # (1,1,K,1) bool
        helper.make_node("Less", ["iKc", "Wsz"], ["cin"]),      # (1,1,1,K) bool
        helper.make_node("And", ["rin", "cin"], ["boxmask"]),   # (1,1,K,K) bool
        # ---- assemble uint8 value grid ----
        helper.make_node("Greater", ["cw", "half"], ["cwb"]),   # (1,1,K,K) bool
        helper.make_node("Where", ["boxmask", "u0", "sent"], ["bg"]),  # 0 / 201
        helper.make_node("Where", ["cwb", "winval", "bg"], ["M"]),     # (1,1,K,K) u8
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),        # (1,1,30,30)
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),          # FREE bool
    ]
    graph = helper.make_graph(
        nodes, "t300_crop_majority",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
