#!/usr/bin/env python3
"""Task 377 minimal rebuild: nested rectangles -> concentric square rings.

Rule (verified 266/266 in numpy): the input contains N strictly-nested filled
rectangles (outermost = whole real grid, origin (0,0)).  Peeling them from the
outside in gives a color sequence L0..L{N-1} (outer->inner).  The output is a
(2N-1)x(2N-1) grid of concentric square rings anchored at the top-left: the
ring at Chebyshev distance d from the center (N-1,N-1) has color L[N-1-d].

Peel: fixed depth 5 (N in {2,3,4,5}).  Region0 = real grid bbox (origin 0,0);
each step reads the corner color cmap[rmin,cmin], then shrinks the region to the
bbox of in-region cells differing from that color.  Bounding boxes use 1-D
row/col projections so the only 2-D float tensor per step is the diff mask.
Output: a precomputed constant DPTMAP[N-2] gives each cell's layer index
(5 = outside) which gathers the 6-vector [L0..L4, -1] -> color map -> one-hot.
"""
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task377.onnx"
TASK = 377
BIG = 99.0


def build():
    idx = np.arange(30, dtype=np.float32)

    DPT = np.full((4, 1, 1, 9, 9), 5, np.int32)
    for ni, N in enumerate([2, 3, 4, 5]):
        cen = N - 1
        for r in range(9):
            for c in range(9):
                d = cen - max(abs(r - cen), abs(c - cen))
                if d >= 0 and r < 2 * N - 1 and c < 2 * N - 1:
                    DPT[ni, 0, 0, r, c] = d

    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "convw"),
        numpy_helper.from_array(np.array([30, 30], np.int64), "sh2d"),
        numpy_helper.from_array(np.array([30, 1], np.int64), "shc"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "shr"),
        numpy_helper.from_array(idx, "idx"),
        numpy_helper.from_array(np.array(BIG, np.float32), "big"),
        numpy_helper.from_array(np.array(-1.0, np.float32), "neg1"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(2, np.int64), "two"),
        numpy_helper.from_array(np.array(0, np.uint8), "zu8"),
        numpy_helper.from_array(np.array(250, np.uint8), "sent"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 21, 21], np.int64), "padv"),
        numpy_helper.from_array(DPT, "DPTMAP"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = []

    # color map (1,1,30,30) -> (30,30) uint8
    nodes.append(helper.make_node("Conv", ["input", "convw"], ["cmap4"]))
    nodes.append(helper.make_node("Cast", ["cmap4"], ["cmapu"], to=TensorProto.UINT8))
    nodes.append(helper.make_node("Reshape", ["cmapu", "sh2d"], ["cmap"]))

    # region0 bbox: origin (0,0); rmax/cmax from present projections
    nodes.append(helper.make_node("ReduceMax", ["input"], ["rany4"], axes=[1, 3], keepdims=0))  # (1,30)
    nodes.append(helper.make_node("ReduceMax", ["input"], ["cany4"], axes=[1, 2], keepdims=0))  # (1,30)
    nodes.append(helper.make_node("Reshape", ["rany4", "idxsh"], ["rany0"]))  # (30,)
    nodes.append(helper.make_node("Reshape", ["cany4", "idxsh"], ["cany0"]))
    init.append(numpy_helper.from_array(np.array([30], np.int64), "idxsh"))
    nodes.append(helper.make_node("Greater", ["rany0", "half"], ["rm0"]))
    nodes.append(helper.make_node("Greater", ["cany0", "half"], ["cm0"]))
    nodes.append(helper.make_node("Where", ["rm0", "idx", "neg1"], ["rwmax0"]))
    nodes.append(helper.make_node("ReduceMax", ["rwmax0"], ["rmax"], keepdims=0))
    nodes.append(helper.make_node("Where", ["cm0", "idx", "neg1"], ["cwmax0"]))
    nodes.append(helper.make_node("ReduceMax", ["cwmax0"], ["cmax"], keepdims=0))
    rmin, cmin, rmax, cmax = "zerof", "zerof", "rmax", "cmax"
    init.append(numpy_helper.from_array(np.array(0.0, np.float32), "zerof"))

    Lnames = []
    active = "one"
    actnames = []
    for k in range(5):
        t = f"p{k}"
        nodes.append(helper.make_node("Cast", [rmin], [f"{t}_ri"], to=TensorProto.INT64))
        nodes.append(helper.make_node("Cast", [cmin], [f"{t}_ci"], to=TensorProto.INT64))
        nodes.append(helper.make_node("Gather", ["cmap", f"{t}_ri"], [f"{t}_row"], axis=0))
        nodes.append(helper.make_node("Gather", [f"{t}_row", f"{t}_ci"], [f"{t}_col"], axis=0))
        Lnames.append(f"{t}_col")
        actnames.append(active)
        if k == 4:
            break  # last layer only needs its corner color, no further shrink

        # diff = inRegion & (cmap != corner)  (region cells are all present)
        # 1-D range masks (tiny) -> region (30,30) uint8 via outer product
        nodes.append(helper.make_node("GreaterOrEqual", ["idx", rmin], [f"{t}_r1"]))
        nodes.append(helper.make_node("LessOrEqual", ["idx", rmax], [f"{t}_r2"]))
        nodes.append(helper.make_node("And", [f"{t}_r1", f"{t}_r2"], [f"{t}_rin1"]))
        nodes.append(helper.make_node("Reshape", [f"{t}_rin1", "shc"], [f"{t}_rin"]))   # (30,1) bool
        nodes.append(helper.make_node("GreaterOrEqual", ["idx", cmin], [f"{t}_c1"]))
        nodes.append(helper.make_node("LessOrEqual", ["idx", cmax], [f"{t}_c2"]))
        nodes.append(helper.make_node("And", [f"{t}_c1", f"{t}_c2"], [f"{t}_cin1"]))
        nodes.append(helper.make_node("Reshape", [f"{t}_cin1", "shr"], [f"{t}_cin"]))   # (1,30) bool
        nodes.append(helper.make_node("And", [f"{t}_rin", f"{t}_cin"], [f"{t}_reg"]))   # (30,30) bool
        nodes.append(helper.make_node("Cast", [f"{t}_reg"], [f"{t}_regu"], to=TensorProto.UINT8))
        # diff (uint8) = regu where colors differ, else 0  (Where: eq -> 0 else region)
        nodes.append(helper.make_node("Equal", ["cmap", f"{t}_col"], [f"{t}_eq"]))      # bool
        nodes.append(helper.make_node("Where", [f"{t}_eq", "zu8", f"{t}_regu"], [f"{t}_diff"]))  # uint8
        # projections
        nodes.append(helper.make_node("ReduceMax", [f"{t}_diff"], [f"{t}_rany"], axes=[1], keepdims=0))
        nodes.append(helper.make_node("ReduceMax", [f"{t}_diff"], [f"{t}_cany"], axes=[0], keepdims=0))
        nodes.append(helper.make_node("Greater", [f"{t}_rany", "zu8"], [f"{t}_rm"]))
        nodes.append(helper.make_node("Greater", [f"{t}_cany", "zu8"], [f"{t}_cm"]))
        nodes.append(helper.make_node("Where", [f"{t}_rm", "idx", "big"], [f"{t}_rwmin"]))
        nodes.append(helper.make_node("ReduceMin", [f"{t}_rwmin"], [f"{t}_nrmin"], keepdims=0))
        nodes.append(helper.make_node("Where", [f"{t}_cm", "idx", "big"], [f"{t}_cwmin"]))
        nodes.append(helper.make_node("ReduceMin", [f"{t}_cwmin"], [f"{t}_ncmin"], keepdims=0))
        nodes.append(helper.make_node("Where", [f"{t}_rm", "idx", "neg1"], [f"{t}_rwmax"]))
        nodes.append(helper.make_node("ReduceMax", [f"{t}_rwmax"], [f"{t}_nrmax"], keepdims=0))
        nodes.append(helper.make_node("Where", [f"{t}_cm", "idx", "neg1"], [f"{t}_cwmax"]))
        nodes.append(helper.make_node("ReduceMax", [f"{t}_cwmax"], [f"{t}_ncmax"], keepdims=0))
        nodes.append(helper.make_node("ReduceMax", [f"{t}_rany"], [f"{t}_hasu"], keepdims=0))
        nodes.append(helper.make_node("Cast", [f"{t}_hasu"], [f"{t}_has"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Sub", ["one", f"{t}_has"], [f"{t}_nh"]))

        def blend(newv, oldv, outn):
            nodes.append(helper.make_node("Mul", [f"{t}_has", newv], [f"{outn}_x"]))
            nodes.append(helper.make_node("Mul", [f"{t}_nh", oldv], [f"{outn}_y"]))
            nodes.append(helper.make_node("Add", [f"{outn}_x", f"{outn}_y"], [outn]))

        blend(f"{t}_nrmin", rmin, f"{t}_rmin")
        blend(f"{t}_ncmin", cmin, f"{t}_cmin")
        blend(f"{t}_nrmax", rmax, f"{t}_rmax")
        blend(f"{t}_ncmax", cmax, f"{t}_cmax")
        rmin, cmin, rmax, cmax = f"{t}_rmin", f"{t}_cmin", f"{t}_rmax", f"{t}_cmax"
        nodes.append(helper.make_node("Mul", [active, f"{t}_has"], [f"{t}_act"]))
        active = f"{t}_act"

    # N = sum active flags ; selector = N-2 (int64)
    Nexpr = actnames[0]
    for a in actnames[1:]:
        new = f"Nsum_{a}"
        nodes.append(helper.make_node("Add", [Nexpr, a], [new]))
        Nexpr = new
    nodes.append(helper.make_node("Cast", [Nexpr], ["Ni"], to=TensorProto.INT64))
    nodes.append(helper.make_node("Sub", ["Ni", "two"], ["selN"]))

    # Lvec6 = [L0..L4, 250]  (uint8; 250 = outside sentinel, matches no channel)
    for i, ln in enumerate(Lnames):
        nodes.append(helper.make_node("Unsqueeze", [ln], [f"Lu{i}"], axes=[0]))
    nodes.append(helper.make_node("Unsqueeze", ["sent"], ["Lu5"], axes=[0]))
    nodes.append(helper.make_node("Concat", [f"Lu{i}" for i in range(6)], ["Lvec"], axis=0))

    # sel (1,1,30,30) int = DPTMAP[selN]; colmap = Lvec[sel]
    nodes.append(helper.make_node("Gather", ["DPTMAP", "selN"], ["sel9"], axis=0))  # (1,1,9,9) int32
    nodes.append(helper.make_node("Gather", ["Lvec", "sel9"], ["om9"], axis=0))     # (1,1,9,9) uint8
    nodes.append(helper.make_node("Pad", ["om9", "padv", "sent"], ["om4"]))         # (1,1,30,30) uint8
    nodes.append(helper.make_node("Equal", ["om4", "rng"], ["output"]))

    graph = helper.make_graph(
        nodes, "t377_nested_rings",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    os.makedirs(f"{ROOT}/data/processed/rebuild_w4", exist_ok=True)
    build()
