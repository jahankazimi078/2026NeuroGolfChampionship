#!/usr/bin/env python3
"""Task 058 minimal rebuild: square spiral of color 3.

Rule (verified 22/22 train+test+arc-gen; exact for every n in 3..30):
The input is an all-zero n x n grid; the output is an n x n inward square
spiral drawn in color 3 (channel 3), background 0.  The spiral is a single
connected wall starting at corner (0,0) going right, with segment run-lengths
  n-1, n-1, n-1, n-3, n-3, n-5, n-5, ... down to 1.

Closed-form per-cell membership (no per-example lookup):
  d   = min(r, c, n-1-r, n-1-c)            (Chebyshev distance to border)
  exc = (r == c+1) AND (2c <= n-2)
        AND NOT(2c == n-2 AND c even)       (the spiral's connecting arm,
                                            with the deepest-even arm cancelled
                                            so the n==2(mod4) centre stays wall)
  S(r,c) = ((d even) XOR exc) AND inside
A cell is color 3 iff S.  All the exc adjustments live on the (1,30) column
vector, so the only (30,30) tensors are d, the parity/equality masks, and the
label -- no per-cell override tensor needed.

n is recovered from the input: present mask P = ReduceSum over channels; n =
max column-sum of P.  All else is constant coordinate arithmetic in uint8
(small ints, wraparound on the masked-out padding is harmless), so the rule
transfers to the hidden examples (same distribution as arc-gen).

Graph (opset 12).  Final Equal vs a uint8 [0..9] range gives a FREE bool
output: channel 0 fires where label==0 (inside, non-spiral), channel 3 where
label==3 (spiral); outside sentinel 99 matches nothing -> pad all-False.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task058.onnx"
TASK = 58
U8 = TensorProto.UINT8


def build():
    f16 = TensorProto.FLOAT16
    init = [
        numpy_helper.from_array(np.arange(30, dtype=np.float16), "rngv"),  # (30,)
        numpy_helper.from_array(np.array([30, 1], np.int64), "shR"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "shC"),
        numpy_helper.from_array(np.float16(1.0), "one"),
        numpy_helper.from_array(np.float16(2.0), "two"),
        numpy_helper.from_array(np.float16(99.0), "sentf"),
        numpy_helper.from_array(np.uint8(2), "two8"),
        numpy_helper.from_array(np.uint8(0), "zero8"),
        numpy_helper.from_array(np.uint8(0), "zero"),
        numpy_helper.from_array(np.uint8(3), "three"),
        numpy_helper.from_array(np.uint8(99), "sent"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1),
                                "rng"),
    ]
    nodes = [
        # row/col index vectors from the shared (30,) range (auto-broadcast)
        helper.make_node("Reshape", ["rngv", "shR"], ["R"]),   # (30,1) f16
        helper.make_node("Reshape", ["rngv", "shC"], ["C"]),   # (1,30) f16
        # present mask Pb (1,1,30,30) bool; n scalar (f16)
        helper.make_node("ReduceSum", ["input"], ["Pf"], axes=[1], keepdims=1),
        helper.make_node("Cast", ["Pf"], ["Pb"], to=TensorProto.BOOL),  # (1,1,30,30)
        helper.make_node("ReduceSum", ["Pf"], ["colsum"], axes=[2], keepdims=0),
        helper.make_node("ReduceMax", ["colsum"], ["nf32"], keepdims=0),
        helper.make_node("Cast", ["nf32"], ["n"], to=f16),             # n
        helper.make_node("Sub", ["n", "one"], ["nm1"]),                # n-1
        helper.make_node("Sub", ["n", "two"], ["nm2"]),                # n-2
        # e = n-1-R (30,1), f = n-1-C (1,30)  (f16 sub, then cast tiny vecs to u8)
        helper.make_node("Sub", ["nm1", "R"], ["e"]),
        helper.make_node("Sub", ["nm1", "C"], ["f"]),
        helper.make_node("Cast", ["R"], ["Ru"], to=U8),
        helper.make_node("Cast", ["C"], ["Cu"], to=U8),
        helper.make_node("Cast", ["e"], ["eu"], to=U8),
        helper.make_node("Cast", ["f"], ["fu"], to=U8),
        # d = min(R,C,e,f) -> (30,30) u8 directly
        helper.make_node("Min", ["Ru", "Cu", "eu", "fu"], ["d"]),
        helper.make_node("Mod", ["d", "two8"], ["pmod"]),
        helper.make_node("Equal", ["pmod", "zero8"], ["ev"]),          # (30,30) bool
        # exc arm: per-column the arm row is c+1 iff column c is a valid arm
        # column; all the column tests live on the (1,30) vector, so only the
        # final Equal(R, arm) is (30,30).
        helper.make_node("Add", ["C", "one"], ["cp1"]),                # (1,30)
        helper.make_node("Mul", ["C", "two"], ["c2"]),                 # (1,30) 2c
        helper.make_node("LessOrEqual", ["c2", "nm2"], ["le"]),        # 2c<=n-2
        helper.make_node("Equal", ["c2", "nm2"], ["eqb"]),             # 2c==n-2
        helper.make_node("Mod", ["Cu", "two8"], ["cmod"]),
        helper.make_node("Equal", ["cmod", "zero8"], ["ceven"]),       # c even
        helper.make_node("And", ["eqb", "ceven"], ["cancel"]),         # (1,30)
        helper.make_node("Not", ["cancel"], ["keep"]),
        helper.make_node("And", ["le", "keep"], ["excB"]),             # (1,30)
        # arm row index for valid columns, else 99 (never matches any R)
        helper.make_node("Where", ["excB", "cp1", "sentf"], ["arm"]),  # (1,30)
        helper.make_node("Equal", ["R", "arm"], ["exc"]),              # (30,30)
        # S = ((ev XOR exc) AND present)
        helper.make_node("Xor", ["ev", "exc"], ["val"]),
        helper.make_node("And", ["val", "Pb"], ["S"]),
        # label (1,1,30,30): 3 if spiral; else 0 if inside; else 99 sentinel
        helper.make_node("Where", ["Pb", "zero", "sent"], ["base"]),
        helper.make_node("Where", ["S", "three", "base"], ["L"]),
        helper.make_node("Equal", ["L", "rng"], ["output"]),  # vs rng (1,10,1,1)
    ]
    graph = helper.make_graph(
        nodes, "t058_spiral",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
