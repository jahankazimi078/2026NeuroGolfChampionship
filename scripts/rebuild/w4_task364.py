#!/usr/bin/env python3
"""Task 364 minimal rebuild: recolor thin color-3 paths by shape class.

Rule (verified 266/266 in numpy, train+test+arc-gen): every 4-connected
component of color 3 is a thin path. Recolor the whole component:
  - contains a branch cell (cell with >=3 of the 4 orthogonal neighbors in the
    component)                              -> color 2  (T / 3-endpoint shapes)
  - else >= 2 corner cells (cell with exactly 2 orthogonal neighbors, one
    vertical & one horizontal = a bend)     -> color 6  (2-turn shapes)
  - else (exactly 1 corner / L shape)       -> color 1
Background stays 0. Corner & branch are local 3x3 features; component-level
verdicts come from masked 3x3 (8-connected) dilation. Distinct components are
>=2 cells apart (verified) so 3x3 dilation re-masked each step never leaks.
Each cell must reach the farthest marker in its component (measured max 8-conn
distance 7); STEPS=9 gives a safety margin.

Key = Y*7+X+1 (1..233): unique within any component (component bbox <= 5x6, so
two cells collide only if identical), and fits uint8 with headroom for the
branch sentinel 250. Both propagation phases run in uint8 (1 channel each).
Phase 1: kMax = corner*key + branch*250, max-propagated. Then per masked cell:
  has_branch <=> kMax > 240.
At the corner with the SMALLER key, the propagated kMax (carried from the larger
corner) exceeds its own key iff the component has a second corner; so
  twoseed = corner & (kMax > own key).
Phase 2: propagate twoseed across the component; two_corners <=> propagated > 0.
Output BOOL (free): Equal(field, rng) where field is 200 (in-grid background),
1/2/6 (path colors), or 250 (pad / unmatched). opset 14 (uint8 Mul/Greater).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task364.onnx"
TASK = 364
STEPS = 9
F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8


def build():
    wv = np.zeros((1, 1, 3, 3), np.float16)
    wv[0, 0, 0, 1] = wv[0, 0, 2, 1] = 1.0   # vert: up, down
    wh = np.zeros((1, 1, 3, 3), np.float16)
    wh[0, 0, 1, 0] = wh[0, 0, 1, 2] = 1.0   # horiz: left, right

    # compact key Y*7+X+1 (1..233): unique within any component (bbox <= 5x6),
    # leaves headroom for the branch sentinel (250). Fits uint8.
    Y, X = np.meshgrid(np.arange(30), np.arange(30), indexing="ij")
    key = (Y * 7 + X + 1).astype(np.float16)

    init = [
        numpy_helper.from_array(wv, "convv"),
        numpy_helper.from_array(wh, "convh"),
        numpy_helper.from_array(np.array([3], np.int64), "s3"),
        numpy_helper.from_array(np.array([4], np.int64), "e4"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array(0.5, np.float16), "h05"),
        numpy_helper.from_array(np.array(0.5, np.float32), "h05f"),
        numpy_helper.from_array(np.array(2.0, np.float16), "two"),
        numpy_helper.from_array(np.array(2.5, np.float16), "h25"),
        numpy_helper.from_array(np.array(240, np.uint8), "n240"),
        # per-cell uint8 corner key (1..233), unique within any component
        numpy_helper.from_array((Y * 7 + X + 1).astype(np.uint8).reshape(1, 1, 30, 30), "keyU"),
        numpy_helper.from_array(np.array(250, np.uint8), "bseed"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        # field sentinels / channel map (uint8)
        numpy_helper.from_array(np.array(200, np.uint8), "bg"),
        numpy_helper.from_array(np.array(250, np.uint8), "pad"),
        numpy_helper.from_array(np.array(1, np.uint8), "c1"),
        numpy_helper.from_array(np.array(2, np.uint8), "c2"),
        numpy_helper.from_array(np.array(6, np.uint8), "c6"),
        numpy_helper.from_array(
            np.array([200, 1, 2, 251, 252, 253, 6, 254, 255, 249],
                     np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    n = []
    n.append(helper.make_node("Slice", ["input", "s3", "e4", "i1"], ["Mf"]))
    n.append(helper.make_node("Cast", ["Mf"], ["Mh"], to=F16))
    n.append(helper.make_node("ReduceSum", ["input", "i1"], ["presf"], keepdims=1))
    n.append(helper.make_node("Conv", ["Mh", "convv"], ["vert"],
                              pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
    n.append(helper.make_node("Conv", ["Mh", "convh"], ["horiz"],
                              pads=[1, 1, 1, 1], kernel_shape=[3, 3]))
    n.append(helper.make_node("Add", ["vert", "horiz"], ["deg"]))
    n.append(helper.make_node("Greater", ["vert", "h05"], ["hv"]))
    n.append(helper.make_node("Greater", ["horiz", "h05"], ["hh"]))
    n.append(helper.make_node("Equal", ["deg", "two"], ["is2"]))
    n.append(helper.make_node("Greater", ["deg", "h25"], ["is3"]))
    n.append(helper.make_node("Greater", ["Mh", "h05"], ["ispath"]))
    n.append(helper.make_node("And", ["ispath", "is2"], ["a1"]))
    n.append(helper.make_node("And", ["a1", "hv"], ["a2"]))
    n.append(helper.make_node("And", ["a2", "hh"], ["corner_b"]))
    n.append(helper.make_node("And", ["ispath", "is3"], ["branch_b"]))
    n.append(helper.make_node("Cast", ["corner_b"], ["corneru"], to=U8))
    n.append(helper.make_node("Cast", ["branch_b"], ["branchu"], to=U8))
    n.append(helper.make_node("Cast", ["ispath"], ["Mu"], to=U8))
    # seed kMax channel (uint8) = corner*keyU + branch*250
    n.append(helper.make_node("Mul", ["corneru", "keyU"], ["ck1"]))
    n.append(helper.make_node("Mul", ["branchu", "bseed"], ["bk"]))
    n.append(helper.make_node("Add", ["ck1", "bk"], ["k0"]))
    # phase 1: uint8 masked dilation
    cur = "k0"
    for i in range(STEPS):
        n.append(helper.make_node("MaxPool", [cur], [f"kp{i}"],
                                  kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        nt = "kMaxu" if i == STEPS - 1 else f"k{i+1}"
        n.append(helper.make_node("Mul", [f"kp{i}", "Mu"], [nt]))
        cur = nt
    # threshold directly in uint8
    n.append(helper.make_node("Greater", ["kMaxu", "n240"], ["hasbr_b"]))
    # twoseed = corner & (kMax > own key)  -> a strictly larger corner exists
    n.append(helper.make_node("Greater", ["kMaxu", "keyU"], ["bigger_b"]))
    n.append(helper.make_node("And", ["corner_b", "bigger_b"], ["twoseed_b"]))
    n.append(helper.make_node("Cast", ["twoseed_b"], ["ss0"], to=U8))
    # phase 2: uint8 masked dilation
    cur = "ss0"
    for i in range(STEPS):
        n.append(helper.make_node("MaxPool", [cur], [f"sp{i}"],
                                  kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        nt = "sMax" if i == STEPS - 1 else f"ss{i+1}"
        n.append(helper.make_node("Mul", [f"sp{i}", "Mu"], [nt]))
        cur = nt
    n.append(helper.make_node("Greater", ["sMax", "u0"], ["two_b"]))
    # field F
    n.append(helper.make_node("Greater", ["presf", "h05f"], ["pres_b"]))
    n.append(helper.make_node("Where", ["pres_b", "bg", "pad"], ["F0"]))
    n.append(helper.make_node("Where", ["two_b", "c6", "c1"], ["pc0"]))
    n.append(helper.make_node("Where", ["hasbr_b", "c2", "pc0"], ["pc1"]))
    n.append(helper.make_node("Where", ["ispath", "pc1", "F0"], ["F"]))
    n.append(helper.make_node("Equal", ["F", "rng"], ["output"]))

    graph = helper.make_graph(
        n, "t364_pathrecolor",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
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
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
