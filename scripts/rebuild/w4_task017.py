#!/usr/bin/env python3
"""Task 017 minimal rebuild: periodic-pattern repair.

Rule (verified 266/266 in numpy): the input is a 21x21 window of an infinite
periodic square-period tiling (period p, 2<=p<=9) with some cells corrupted to
color 0. A shift by p is a "consistent period" iff every overlapping cell pair
(a,b) under that shift satisfies a==b or a==0 or b==0, in BOTH axes. Let p* be
the smallest consistent period. Reconstruct by collapsing the grid onto its p*xp*
residue tile via max over each residue class (corrupted 0-cells lose to the real
color), then tiling that p*xp* block back over the 21x21 window. Non-zero input
cells are never changed; color 0 never appears in a true output (channel 0 is the
corruption marker) and padding is all-zero (channel sum 0).

Graph (opset 12) on a 21x21 uint8 color grid:
  Conv 1x1 weights [0..9] : one-hot (1,10,30,30) -> color grid -> uint8 -> crop.
  per candidate p (2..9):
    flag_p = AND over (a==b | a==0 | b==0) for both axes   (scalar bool)
    recon_p = Slice(Tile(ReduceMax(Reshape(pad(g)))))      ((21,21) uint8)
  select smallest consistent p* via a Where chain (large->small).
  output: pad to 30x30 with sentinel 255, Equal with [0..9] -> bool one-hot.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task017.onnx"
TASK = 17
N = 21
# Candidate periods. A true period p is recovered by any multiple of p in this
# set (period p ==> period kp also consistent, and recon_{kp} of a period-p
# pattern is exact), so {4,5,6,7,8,9} covers every period 2..9 (2->4, 3->6,
# 4->4, ...). Verified 266/266 on real data and on synthetic periods 2..9.
PERIODS = [4, 5, 6, 7, 8, 9]


def build():
    init, nodes, seen = [], [], set()

    def ci(arr, name):
        if name not in seen:
            seen.add(name)
            init.append(numpy_helper.from_array(arr, name))
        return name

    z = ci(np.array(0, np.uint8), "z")

    # one-hot (1,10,30,30) -> color grid -> uint8 (30,30) -> crop (21,21)
    ci(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "cw")
    nodes.append(helper.make_node("Conv", ["input", "cw"], ["cgf"]))  # (1,1,30,30) f32
    nodes.append(helper.make_node("Cast", ["cgf"], ["cgu"], to=TensorProto.UINT8))  # (1,1,30,30) u8
    nodes.append(helper.make_node(
        "Slice", ["cgu", ci(np.array([0, 0], np.int64), "zz2"),
                  ci(np.array([N, N], np.int64), "nn2"), ci(np.array([2, 3], np.int64), "ax23")], ["cgc"]))  # (1,1,21,21)
    nodes.append(helper.make_node("Reshape", ["cgc", ci(np.array([N, N], np.int64), "snn")], ["g"]))

    # shared corruption mask gz = (g == 0)
    nodes.append(helper.make_node("Equal", ["g", z], ["gz"]))

    flags = {}
    recons = {}
    for p in PERIODS:
        # recon_p: pad g to (m2,m2), reshape (reps,p,reps,p), ReduceMax axes (0,2)
        # -> residue tile (p,p); then de-tile to (N,N) via two Gathers with mod-indices
        # recon[r,c] = tile[r%p, c%p].
        reps = -(-N // p)
        m2 = reps * p
        pad_amt = m2 - N
        if pad_amt:
            nodes.append(helper.make_node("Pad", ["g", ci(np.array([0, 0, pad_amt, pad_amt], np.int64), "rp_%d" % p), z], ["gp_%d" % p]))
            src = "gp_%d" % p
        else:
            src = "g"
        nodes.append(helper.make_node("Reshape", [src, ci(np.array([reps, p, reps, p], np.int64), "rs_%d" % p)], ["gr_%d" % p]))
        nodes.append(helper.make_node("ReduceMax", ["gr_%d" % p], ["tile_%d" % p], axes=[0, 2], keepdims=0))  # (p,p)
        modidx = np.arange(N, dtype=np.int64) % p
        nodes.append(helper.make_node("Gather", ["tile_%d" % p, ci(modidx, "mi_%d" % p)], ["tg_%d" % p], axis=0))  # (N,p)
        nodes.append(helper.make_node("Gather", ["tg_%d" % p, "mi_%d" % p], ["recon_%d" % p], axis=1))  # (N,N)
        recons[p] = "recon_%d" % p

        # flag_p = recon_p matches g on every nonzero cell: all( (recon==g) | (g==0) )
        nodes.append(helper.make_node("Equal", ["recon_%d" % p, "g"], ["eqm_%d" % p]))
        nodes.append(helper.make_node("Or", ["eqm_%d" % p, "gz"], ["okm_%d" % p]))
        nodes.append(helper.make_node("Cast", ["okm_%d" % p], ["oku_%d" % p], to=TensorProto.UINT8))
        nodes.append(helper.make_node("ReduceMin", ["oku_%d" % p], ["mn_%d" % p], keepdims=0))
        nodes.append(helper.make_node("Cast", ["mn_%d" % p], ["flag_%d" % p], to=TensorProto.BOOL))
        flags[p] = "flag_%d" % p

    # select smallest consistent p via Where chain (largest -> smallest so smallest wins)
    acc = recons[PERIODS[-1]]
    for p in reversed(PERIODS[:-1]):
        nw = "acc_%d" % p
        nodes.append(helper.make_node("Where", [flags[p], recons[p], acc], [nw]))
        acc = nw

    # output: reshape acc to (1,1,21,21), pad to (1,1,30,30) with sentinel 255,
    # Equal with [0..9] -> (1,10,30,30) bool (padding cells match no color -> all False).
    nodes.append(helper.make_node("Reshape", [acc, ci(np.array([1, 1, N, N], np.int64), "s11nn")], ["g4"]))
    nodes.append(helper.make_node("Pad", ["g4", ci(np.array([0, 0, 0, 0, 0, 0, 9, 9], np.int64), "opad"),
                                          ci(np.array(255, np.uint8), "sent")], ["gpad"]))
    nodes.append(helper.make_node("Equal", ["gpad", ci(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng")], ["output"]))

    graph = helper.make_graph(
        nodes, "t017_periodic_repair",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
