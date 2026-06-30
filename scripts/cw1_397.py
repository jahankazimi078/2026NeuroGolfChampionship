#!/usr/bin/env python3
"""Conv-free builder for task397 (gray-drop / distinct-color-count rule).

Rule (numpy-verified 0/266 on train+test+arc-gen):
Each isolated 2x2 block of nonzero colors drops a 2-wide column of gray (color 3)
straight down, starting immediately below the block. The drop LENGTH equals the
number of DISTINCT colors in the 2x2 block (1..4). Everything else is unchanged.

Boolean formulation (verified 0/266), all on a 10x10 grid:
  A=idx[t,c], B=idx[t,c+1], C=idx[t+1,c], D=idx[t+1,c+1]
  e2=B!=A, e3=(C!=A)&(C!=B), e4=(D!=A)&(D!=B)&(D!=C)
  valid = A!=0 & B!=0 & C!=0
  ge1=valid; ge2=valid&(e2|e3|e4); ge3=valid&((e2&e3)|(e2&e4)|(e3&e4)); ge4=valid&(e2&e3&e4)
  Mk_col = ge_k | ge_k[r,c-1]
  gray = OR_{k=1..4} Mk_col[r-1-k, c]
  out_idx = where(gray, 3, idx)

Comparisons use int32 Equal/Not (bool 1-byte tensors). Shifts are single Slices
off a once-padded fp16 copy of the source grid (Pad supports only float in opset
10). opset 10; no Conv/Einsum/Loop; static shapes.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, helper

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

G = 10
FP16 = onnx.TensorProto.FLOAT16
INT32 = onnx.TensorProto.INT32


class Builder:
    def __init__(self):
        self.nodes = []
        self.inits = []
        self._sl = {}

    def init(self, name, arr):
        self.inits.append(numpy_helper.from_array(np.asarray(arr), name=name))
        return name

    def n(self, op, ins, out, **kw):
        self.nodes.append(helper.make_node(op, list(ins), [out], **kw))
        return out

    def padf(self, x, out, m):
        self.n("Pad", [x], out, mode="constant", value=0.0,
               pads=[0, 0, m, m, 0, 0, m, m])
        return out

    def sl(self, padded, m, out, dr, dc):
        rs, cs = m + dr, m + dc
        if (rs, cs) not in self._sl:
            nm = f"_S{rs}_{cs}"
            self.init(nm + "s", np.array([rs, cs], dtype=np.int64))
            self.init(nm + "e", np.array([rs + G, cs + G], dtype=np.int64))
            self._sl[(rs, cs)] = (nm + "s", nm + "e")
        s, e = self._sl[(rs, cs)]
        self.n("Slice", [padded, s, e, "sax"], out)
        return out


def make_model():
    b = Builder()
    input_info = helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = helper.make_tensor_value_info("output", FP16, ng._GRID_SHAPE)

    b.init("ch10i", np.arange(10, dtype=np.int32).reshape(1, 10, 1, 1))
    b.init("zeroi", np.array(0, dtype=np.int32))
    b.init("three16", np.asarray(3.0, dtype=np.float16))
    b.init("sax", np.array([2, 3], dtype=np.int64))
    b.init("in_st", np.array([0, 0], dtype=np.int64))
    b.init("in_en", np.array([G, G], dtype=np.int64))

    # idx (int32) on the 10x10 region
    b.n("Slice", ["input", "in_st", "in_en", "sax"], "in10")
    b.n("ArgMax", ["in10"], "idx64", axis=1, keepdims=1)
    b.n("Cast", ["idx64"], "idx", to=INT32)            # (1,1,10,10) int32

    # Shifts off idx must go through float (Pad is float-only): make one fp16 padded copy.
    b.n("Cast", ["idx"], "idxf", to=FP16)
    b.padf("idxf", "idxfP", 1)
    b.sl("idxfP", 1, "Bf", 0, 1)
    b.sl("idxfP", 1, "Cf", 1, 0)
    b.sl("idxfP", 1, "Df", 1, 1)
    b.n("Cast", ["Bf"], "B", to=INT32)
    b.n("Cast", ["Cf"], "C", to=INT32)
    b.n("Cast", ["Df"], "D", to=INT32)

    def neq(x, y, out):
        b.n("Equal", [x, y], out + "_eq")
        b.n("Not", [out + "_eq"], out)
        return out

    # newness indicators (bool)
    neq("B", "idx", "e2")
    neq("C", "idx", "cA")
    neq("C", "B", "cB")
    b.n("And", ["cA", "cB"], "e3")
    neq("D", "idx", "dA")
    neq("D", "B", "dB")
    neq("D", "C", "dC")
    b.n("And", ["dA", "dB"], "dAB")
    b.n("And", ["dAB", "dC"], "e4")

    # validity (bool): A,B,C != 0
    neq("idx", "zeroi", "vA")
    neq("B", "zeroi", "vB")
    neq("C", "zeroi", "vC")
    b.n("And", ["vA", "vB"], "vAB")
    b.n("And", ["vAB", "vC"], "valid")

    # ge_k = valid & (distinct>=k)
    # ge1 = valid
    # ge2 = valid & (e2|e3|e4)
    b.n("Or", ["e2", "e3"], "o23")
    b.n("Or", ["o23", "e4"], "any2")
    b.n("And", ["valid", "any2"], "ge2")
    # ge3 = valid & ((e2&e3)|(e2&e4)|(e3&e4))
    b.n("And", ["e2", "e3"], "p23")
    b.n("And", ["e2", "e4"], "p24")
    b.n("And", ["e3", "e4"], "p34")
    b.n("Or", ["p23", "p24"], "pa")
    b.n("Or", ["pa", "p34"], "atleast2")
    b.n("And", ["valid", "atleast2"], "ge3")
    # ge4 = valid & e2&e3&e4
    b.n("And", ["p23", "e4"], "all3")
    b.n("And", ["valid", "all3"], "ge4")

    # For each k, Mcol = ge_k | ge_k[r,c-1]; gray contribution = Mcol[r-1-k, c].
    # Implement the two shifts per k on a fp16 padded copy of ge_k, then bool-Or
    # into a running gray. ge1==valid.
    ge = {1: "valid", 2: "ge2", 3: "ge3", 4: "ge4"}
    gray_terms = []
    for k in range(1, 5):
        gk = ge[k]
        gkf = b.n("Cast", [gk], f"gkf{k}", to=FP16)
        b.padf(gkf, f"gkfP{k}", 1 + k)          # margin covers left(-1) and up(-(1+k))
        m = 1 + k
        # left neighbor (dc=-1, dr=0)
        b.sl(f"gkfP{k}", m, f"gkL{k}", 0, -1)
        b.n("Cast", [f"gkL{k}"], f"gkLb{k}", to=onnx.TensorProto.BOOL)
        b.n("Or", [gk, f"gkLb{k}"], f"Mcol{k}")     # bool, at (t,c)
        # shift Mcol down to (r) i.e. value at (r-1-k,c): need fp16 pad again
        mcf = b.n("Cast", [f"Mcol{k}"], f"mcf{k}", to=FP16)
        b.padf(mcf, f"mcfP{k}", m)
        b.sl(f"mcfP{k}", m, f"drop{k}", -(1 + k), 0)
        b.n("Cast", [f"drop{k}"], f"dropb{k}", to=onnx.TensorProto.BOOL)
        gray_terms.append(f"dropb{k}")

    cur = gray_terms[0]
    for i, t in enumerate(gray_terms[1:], 1):
        out = "gray" if i == 3 else f"gor{i}"
        b.n("Or", [cur, t], out)
        cur = out

    # out_idx = idx + gray*(3 - idx)  (fp16): keeps idx, sets 3 where gray.
    b.n("Cast", ["gray"], "grayf", to=FP16)
    b.n("Cast", ["idx"], "idxf2", to=FP16)
    b.n("Sub", ["three16", "idxf2"], "diff3")
    b.n("Mul", ["grayf", "diff3"], "delta")
    b.n("Add", ["idxf2", "delta"], "out_idx")
    b.n("Cast", ["out_idx"], "oi_int", to=INT32)

    # one-hot (1,10,10,10) via int Equal, pad to (1,10,30,30)
    b.n("Equal", ["oi_int", "ch10i"], "oh_bool")
    b.n("Cast", ["oh_bool"], "oh16", to=FP16)
    b.n("Pad", ["oh16"], "output", mode="constant", value=0.0,
        pads=[0, 0, 0, 0, 0, 0, 20, 20])

    graph = helper.make_graph(b.nodes, "gray_drop", [input_info], [output_info], b.inits)
    return helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def main():
    out_dir = ROOT / "data" / "processed" / "campaign_w1_b" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "task397.onnx"
    onnx.save(make_model(), path)
    import importlib.util
    spec = importlib.util.spec_from_file_location("cw1_lib", str(ROOT / "scripts" / "cw1_lib.py"))
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    ex = json.load(open(ROOT / "data" / "raw" / "neurogolf-2026" / "task397.json"))
    mem, params, wrong = lib.cost_and_verify(str(path), ex)
    print(f"task397: mem={mem} params={params} cost={mem+params} wrong={wrong}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
