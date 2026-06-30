#!/usr/bin/env python3
"""Conv-free diagonal-band model for task034 (opset 10, fp16 working grid).

Rule (verified exact on all 267 examples = 4 train + 1 test + 262 arc-gen):
Each input is a single 2x2 block of two colors: the marker color 2 and one ray
color c (1-9). Each cell of the block that holds the marker 2 sits at one of the
four corners of the block; its corner orientation picks a diagonal direction
d=(2*tr-1, 2*tc-1). For every direction that is "present" (some 2-cell occupies
that corner), the entire 2x2 block footprint is streaked diagonally in direction
d for all k>=0 (a width-3 anti/main-diagonal band), recolored to c. The output is
the union (Max) of those bands.

Pure per-pixel form on the full grid (nz = input!=0, two = input==2):
  for each diagonal d=(dr,dc):
    corner2_d = two AND (nz(y+dr,x+dc)==0) AND (nz(y-dr,x-dc)!=0)   # a 2 at the d-corner
    present_d = any(corner2_d)                                       # grid scalar
    streak_d  = OR_{k>=0} nz(y-k*dr, x-k*dc)   (doubling: shifts 1,2,4,8)
    band_d    = present_d * streak_d
  mask = max_d band_d ;  output = c where mask else 0.

All logic runs on a 9x9 fp16 working crop (the active region always lies in the
top-left 9x9; shifts beyond it vanish), so every intermediate is 81*2=162 bytes.
The 10-channel output is materialised only at the free `output` node via
Equal(idx_full, arange(10)). opset-10: shifts are Slice+Concat with constant-zero
blocks (no float Pad needed since the grid is already fp16).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

FP16 = TensorProto.FLOAT16
W = 9  # working crop size

_init = []
_nodes = []
_seen = set()


def add_init(arr, name):
    if name not in _seen:
        _init.append(numpy_helper.from_array(arr, name=name))
        _seen.add(name)
    return name


def node(op, ins, outs, **kw):
    _nodes.append(helper.make_node(op, ins, outs, **kw))
    return outs[0]


def zeros_const(rows, cols, name):
    return add_init(np.zeros((1, 1, rows, cols), dtype=np.float16), name)


def shift(src, dy, dx, tag):
    """Emit res(y,x)=src(y-dy,x-dx) on a (1,1,W,W) fp16 grid via Pad+Slice (2 nodes).

    Pad the source (opset-10 fp16 Pad, value 0) so the desired window lands in the
    top-left WxW, then Slice it out. Both axes are handled by the single Pad.
    """
    # Pad only the needed side per axis (minimal padded tensor), then slice the WxW
    # window. res(y,x)=src(y-dy,x-dx). pad top=max(dy,0) etc; slice start (max(-dy,0),max(-dx,0)).
    pt, pb = max(dy, 0), max(-dy, 0)
    pl, pr = max(dx, 0), max(-dx, 0)
    padded = node("Pad", [src], [f"{tag}_pad"], mode="constant", value=0.0,
                  pads=[0, 0, pt, pl, 0, 0, pb, pr])
    rs, cs = max(-dy, 0), max(-dx, 0)
    return node("Slice", [padded,
                          add_init(np.array([rs, cs], np.int64), f"slS_{rs}_{cs}"),
                          add_init(np.array([rs + W, cs + W], np.int64), f"slE_{rs}_{cs}"),
                          add_init(np.array([2, 3], np.int64), "slax")],
                [f"{tag}_sh"])


def make_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = helper.make_tensor_value_info("output", FP16, ng._GRID_SHAPE)

    one = add_init(np.array(1.0, np.float16), "one")
    two_s = add_init(np.array(2.0, np.float16), "two")

    # Derive masks straight from the one-hot input (no ArgMax int64 floor). Crop the
    # input to the active 9x9 top-left region and Cast to fp16 (810 elems).
    node("Slice", ["input",
                   add_init(np.array([0, 0], np.int64), "crop_start"),
                   add_init(np.array([W, W], np.int64), "crop_end"),
                   add_init(np.array([2, 3], np.int64), "crop_ax")],
         ["in9_f"])  # (1,10,9,9) fp32; the only full-grid tensor (no fp16 copy kept)

    # nz = (idx != 0): background channel0 is hot exactly where idx==0. Slice ch0
    # from the fp32 crop, cast only the small (1,1,9,9) result.
    node("Slice", ["in9_f",
                   add_init(np.array([0], np.int64), "ch0s"),
                   add_init(np.array([1], np.int64), "ch1e"),
                   add_init(np.array([1], np.int64), "ax1")],
         ["bg_f"])  # (1,1,9,9) fp32
    node("Cast", ["bg_f"], ["bg"], to=FP16)
    node("Sub", [one, "bg"], ["nz"])  # 1 where any color present

    # twom = onehot channel 2 (the marker color).
    node("Slice", ["in9_f",
                   add_init(np.array([2], np.int64), "ch2s"),
                   add_init(np.array([3], np.int64), "ch3e"),
                   add_init(np.array([1], np.int64), "ax1")],
         ["twom_f"])  # (1,1,9,9) fp32
    node("Cast", ["twom_f"], ["twom"], to=FP16)

    # ray color c = the single non-2 color present. Reduce the fp32 crop over space
    # to a per-channel presence vector (1,10,1,1), cast small, then take the max
    # channel index among present non-2 channels.
    node("ReduceSum", ["in9_f"], ["chsum_f"], axes=[2, 3], keepdims=1)  # (1,10,1,1) fp32
    node("Cast", ["chsum_f"], ["chsum"], to=FP16)
    node("Clip", ["chsum"], ["chpres"], min=0.0, max=1.0)           # presence per channel
    # weight by channel index, but zero out channel 2 (marker) and channel 0.
    chmask = add_init(
        (np.arange(10, dtype=np.float16) * (np.arange(10) != 2)).reshape(1, 10, 1, 1),
        "chmask")  # [0,1,0,3,4,5,6,7,8,9]
    node("Mul", ["chpres", chmask], ["cw"])
    node("ReduceMax", ["cw"], ["cval"], axes=[1], keepdims=1)  # (1,1,1,1) ray color

    dirs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    # Precompute the 4 single-step diagonal shifts of nz once: step1[d] = nz(y-dr,x-dc).
    # inward(d) = step1[d];  outward(d) = nz(y+dr,x+dc) = step1[-d].
    step1 = {d: shift("nz", d[0], d[1], f"st1_{i}") for i, d in enumerate(dirs)}

    band_names = []
    for di, (dr, dc) in enumerate(dirs):
        tag = f"d{di}"
        inward = step1[(dr, dc)]
        outward = step1[(-dr, -dc)]
        out_empty = node("Sub", [one, outward], [f"{tag}_oe"])
        corner = node("Mul", ["twom", out_empty], [f"{tag}_c1"])
        corner = node("Mul", [corner, inward], [f"{tag}_corner"])
        node("ReduceSum", [corner], [f"{tag}_psum"], keepdims=1)  # (1,1,1,1)
        present = node("Clip", [f"{tag}_psum"], [f"{tag}_present"], min=0.0, max=1.0)
        # streak via doubling (steps 1,2,4 cover k<=7, enough on the 9-wide grid).
        # step p=1 reuses the precomputed single-step shift.
        s = node("Max", ["nz", inward], [f"{tag}_str1"])
        for p in (2, 4):
            sh = shift(s, p * dr, p * dc, f"{tag}_s{p}")
            s = node("Max", [s, sh], [f"{tag}_str{p}"])
        band = node("Mul", [s, present], [f"{tag}_band"])
        band_names.append(band)

    # union of bands
    m = band_names[0]
    for k in range(1, 4):
        m = node("Max", [m, band_names[k]], [f"union{k}"])

    # band mask m in {0,1} on 9x9; each cell is either background (color 0) or the
    # ray color c. Build the per-grid color one-hot vectors ohc/oh0 (both (1,10,1,1))
    # and select per cell with a single Where -> exactly ONE full (1,10,9,9) tensor.
    arange = add_init(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "arange10")
    node("Sub", ["cval", arange], ["c_diff"])            # (1,10,1,1)
    node("Mul", ["c_diff", "c_diff"], ["c_sq"])
    node("Clip", ["c_sq"], ["c_clip"], min=0.0, max=1.0)
    node("Sub", [one, "c_clip"], ["ohc"])                # (1,10,1,1): one-hot of color c
    oh0 = add_init(np.eye(10, dtype=np.float16)[0].reshape(1, 10, 1, 1), "oh0")  # color-0 one-hot

    node("Cast", [m], ["m_b"], to=TensorProto.BOOL)      # (1,1,9,9) bool band mask
    node("Where", ["m_b", "ohc", oh0], ["oh9"])          # (1,10,9,9): ohc where band else e0

    # spatially zero-pad (1,10,9,9) -> (1,10,30,30) at the free `output` node.
    # opset-10 Pad operates on fp16 and takes pads/value as attributes, so no
    # zero-constant initializer (params) or extra full-grid intermediate (mem).
    node("Pad", ["oh9"], ["output"], mode="constant", value=0.0,
         pads=[0, 0, 0, 0, 0, 0, 30 - W, 30 - W])

    graph = helper.make_graph(_nodes, "diag_band_034", [input_info], [output_info], _init)
    return helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def main() -> int:
    import importlib.util, json
    spec = importlib.util.spec_from_file_location("cw1_lib", str(ROOT / "scripts" / "cw1_lib.py"))
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    ex = json.load(open(ROOT / "data" / "raw" / "neurogolf-2026" / "task034.json"))

    out_dir = ROOT / "data" / "processed" / "campaign_w1_b" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_task034_tmp.onnx"
    onnx.save(make_model(), tmp)
    mem, params, wrong = lib.cost_and_verify(str(tmp), ex)
    cost = mem + params
    print(f"mem={mem} params={params} cost={cost} wrong={wrong}  (baseline 18294)")
    final = out_dir / "task034.onnx"
    if wrong == 0 and cost < 18294:
        os.replace(tmp, final)
        print(f"WIN -> wrote {final}")
    else:
        if tmp.exists():
            tmp.unlink()
        if final.exists():
            final.unlink()
        print("kept (no win); removed any model file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
