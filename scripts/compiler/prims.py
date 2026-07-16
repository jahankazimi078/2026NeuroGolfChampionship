#!/usr/bin/env python
"""Reusable near-floor ONNX fragments for the re-derivation factory.

These are OPTIONAL conveniences — the proven cheap patterns from the June campaign and the
mined leader graphs, packaged so a builder can drop one in and know its cost. Most tasks
still need a bespoke graph (compose these or hand-build with emit.helpers); reach for a
primitive only when the task's rule matches it exactly.

Each fragment returns (nodes, inits, value_infos, out_name) and has a documented cost.
All emit ONLY safe_vocab (op,dtype) combos. `input` is (1,10,30,30) FLOAT (free); the caller
wires out_name into the next fragment or renames it 'output' (free) as the final tensor.

Cost reminders (see scripts/discovery/KIT.md): memory = Σ intermediate bytes (input/output
free, bool/uint8=1B, f16=2B, f32=4B); params = initializer element count (dtype-free).
"""
import numpy as np
from onnx import helper, TensorProto as T
from emit import init, vi, tensor_bytes  # noqa: F401  (re-exported for builders)


def recolor_gather(mapping, out_name="output", in_name="input"):
    """Channel-axis recolor/permute: output[:,k] = input[:, mapping[k]]. THE 22.7-pt floor.
    Cost: 10 params (the index), 0 memory (writes straight to the free output).
    `mapping` is a length-10 int list: output channel k reads input channel mapping[k].
    """
    idx = np.asarray(mapping, np.int64)
    assert idx.shape == (10,), "mapping must be length-10 (one source channel per output color)"
    nodes = [helper.make_node("Gather", [in_name, "_recolor_idx"], [out_name], axis=1)]
    return nodes, [init("_recolor_idx", idx)], [], out_name


def decode_grid(out_name="idxgrid", in_name="input", dtype="uint8", prefix="_dg"):
    """1x1 Conv decode of the one-hot to a single-channel color-index grid (color = argmax channel).
    weight = [[0],[1],...,[9]] so Conv sums k*onehot_k = the color id. THE universal compression head.
    Cost: params 10 (conv weight); memory = one (1,1,30,30) intermediate.
      dtype 'float32' -> 3600B (Conv-native, always safe), 'float16' -> +Cast 1800B, 'uint8' -> +Cast 900B.
    Returns the index grid; caller derives cheap masks from it. Conv output is f32 (ORT requires X,W
    same dtype); if dtype!='float32' a Cast is appended (Cast|<DTYPE> must be in safe_vocab).
    """
    w = np.arange(10, dtype=np.float32).reshape(10, 1, 1, 1)
    f32 = f"{prefix}_f32"
    nodes = [helper.make_node("Conv", [in_name, f"{prefix}_w"], [f32], kernel_shape=[1, 1])]
    inits = [init(f"{prefix}_w", w)]
    vis = [vi(f32, T.FLOAT, [1, 1, 30, 30])]
    if dtype == "float32":
        # rename f32 as the requested out
        nodes[0].output[0] = out_name
        vis = [vi(out_name, T.FLOAT, [1, 1, 30, 30])]
        return nodes, inits, vis, out_name
    to = {"float16": T.FLOAT16, "uint8": T.UINT8, "int32": T.INT32}[dtype]
    nodes.append(helper.make_node("Cast", [f32], [out_name], to=to))
    vis.append(vi(out_name, to, [1, 1, 30, 30]))
    return nodes, inits, vis, out_name


def onehot_tail_equal(idxgrid, levels=range(10), out_name="output", prefix="_ot", out_dtype=T.BOOL):
    """Final one-hot-ization: output[:,k] = (idxgrid == k). Writes to the free output tensor.
    Cost: 10 params (the levels (1,10,1,1) bank); 0 memory (output is free). idxgrid must broadcast
    against (1,10,1,1) — i.e. be (1,1,30,30). Equal|BOOL is in safe_vocab.
    """
    bank = np.asarray(list(levels), np.uint8).reshape(1, 10, 1, 1)
    # idxgrid is (1,1,30,30); Equal broadcasts to (1,10,30,30) written straight to output
    nodes = [helper.make_node("Equal", [idxgrid, f"{prefix}_levels"], [out_name])]
    return nodes, [init(f"{prefix}_levels", bank)], [], out_name


def geom_transpose(perm, out_name="output", in_name="input"):
    """Geometric flip/transpose in one op, zero params, zero memory (writes to free output).
    perm is a length-4 permutation of (0,1,2,3). E.g. transpose H,W = (0,1,3,2).
    """
    return [helper.make_node("Transpose", [in_name], [out_name], perm=list(perm))], [], [], out_name
