"""cw2 task246: draw an L-shaped color-8 connector between marker color-2 and marker color-3.
Horizontal segment along marker-2's row (between the two cols); vertical along marker-3's col
(between the two rows). Markers preserved. Conv-free, opset-13.

Saving vs current: current builds two (1,10,30,*) channel-profiles (1200B each). Here we slice the
two relevant channels first (900B) then reduce to tiny row/col profiles, avoiding the 1200B tensors.

Verified 0-wrong on all 266 examples (numpy).
"""
import os, numpy as np, onnx
from onnx import helper, TensorProto as TP

H = W = 30
OUT_DIR = (str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/processed/campaign_w2_H/models')


def build():
    nodes, inits = [], []

    def C(name, arr, dtype):
        inits.append(helper.make_tensor(name, dtype, list(arr.shape), arr.flatten().tolist()))

    C("ax1", np.array([1], np.int64), TP.INT64)
    C("s2", np.array([2], np.int64), TP.INT64)
    C("e3", np.array([3], np.int64), TP.INT64)
    C("e4", np.array([4], np.int64), TP.INT64)
    C("half", np.array(0.5, np.float32), TP.FLOAT)

    # channel slices (900B f32 each)
    nodes.append(helper.make_node("Slice", ["input", "s2", "e3", "ax1"], ["is2"], name="is2"))  # color2 plane
    nodes.append(helper.make_node("Slice", ["input", "e3", "e4", "ax1"], ["is3"], name="is3"))  # color3 plane

    # reduce to tiny row/col profiles, then coordinate = sum(profile*index)
    Rcol = np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1)
    Crow = np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30)
    C("Rcol", Rcol, TP.FLOAT)
    C("Crow", Crow, TP.FLOAT)
    C("ax3", np.array([3], np.int64), TP.INT64)
    C("ax2", np.array([2], np.int64), TP.INT64)

    def coords(plane, pfx):
        # row profile (1,1,30,1), col profile (1,1,1,30)
        nodes.append(helper.make_node("ReduceSum", [plane, "ax3"], [pfx + "rp"], keepdims=1, name=pfx + "rp"))
        nodes.append(helper.make_node("ReduceSum", [plane, "ax2"], [pfx + "cp"], keepdims=1, name=pfx + "cp"))
        # coordinate = sum(profile * index)
        nodes.append(helper.make_node("Mul", [pfx + "rp", "Rcol"], [pfx + "rx"], name=pfx + "rx"))
        nodes.append(helper.make_node("ReduceSum", [pfx + "rx", "ax2"], [pfx + "r"], keepdims=1, name=pfx + "r"))  # (1,1,1,1)
        nodes.append(helper.make_node("Mul", [pfx + "cp", "Crow"], [pfx + "cx"], name=pfx + "cx"))
        nodes.append(helper.make_node("ReduceSum", [pfx + "cx", "ax3"], [pfx + "c"], keepdims=1, name=pfx + "c"))  # (1,1,1,1)
        return pfx + "r", pfx + "c"

    r2, c2 = coords("is2", "a")  # marker 2 row/col
    r3, c3 = coords("is3", "b")  # marker 3 row/col

    # broadcast index grids (1,1,30,1) and (1,1,1,30)
    C("Rg", Rcol, TP.FLOAT)
    C("Cg", Crow, TP.FLOAT)
    C("zero", np.array(0.0, np.float32), TP.FLOAT)

    # horizontal segment: row == r2 AND col between c2,c3 inclusive
    nodes.append(helper.make_node("Equal", ["Rg", r2], ["rowEq2"], name="rowEq2"))  # (1,1,30,1) bool
    nodes.append(helper.make_node("Sub", ["Cg", c2], ["cmc2"], name="cmc2"))  # (1,1,1,30)
    nodes.append(helper.make_node("Sub", ["Cg", c3], ["cmc3"], name="cmc3"))
    nodes.append(helper.make_node("Mul", ["cmc2", "cmc3"], ["cprod"], name="cprod"))
    nodes.append(helper.make_node("LessOrEqual", ["cprod", "zero"], ["cbetw"], name="cbetw"))  # (1,1,1,30) bool
    nodes.append(helper.make_node("And", ["rowEq2", "cbetw"], ["horiz"], name="horiz"))  # (1,1,30,30) bool

    # vertical segment: col == c3 AND row between r2,r3 inclusive
    nodes.append(helper.make_node("Equal", ["Cg", c3], ["colEq3"], name="colEq3"))  # (1,1,1,30) bool
    nodes.append(helper.make_node("Sub", ["Rg", r2], ["rmr2"], name="rmr2"))
    nodes.append(helper.make_node("Sub", ["Rg", r3], ["rmr3"], name="rmr3"))
    nodes.append(helper.make_node("Mul", ["rmr2", "rmr3"], ["rprod"], name="rprod"))
    nodes.append(helper.make_node("LessOrEqual", ["rprod", "zero"], ["rbetw"], name="rbetw"))  # (1,1,30,1) bool
    nodes.append(helper.make_node("And", ["colEq3", "rbetw"], ["vert"], name="vert"))  # (1,1,30,30) bool

    nodes.append(helper.make_node("Or", ["horiz", "vert"], ["path"], name="path"))  # bool

    # marker masks (single cells) from the planes (>0.5)
    nodes.append(helper.make_node("Greater", ["is2", "half"], ["m2"], name="m2"))  # (1,1,30,30) bool
    nodes.append(helper.make_node("Greater", ["is3", "half"], ["m3"], name="m3"))

    # in-grid mask (to keep background code only inside the grid): any input channel set
    nodes.append(helper.make_node("ReduceMax", ["input"], ["ingf"], axes=[1], keepdims=1, name="ingf"))  # (1,1,30,30) f32
    nodes.append(helper.make_node("Greater", ["ingf", "half"], ["ingrid"], name="ingrid"))

    # assemble idx (code = color+1; padding 0): bg->1; path->9 (color8+1); m2->3; m3->4
    C("c1", np.array(1, np.uint8), TP.UINT8)
    C("c0", np.array(0, np.uint8), TP.UINT8)
    C("c9", np.array(9, np.uint8), TP.UINT8)  # color8 -> code9
    C("c3u", np.array(3, np.uint8), TP.UINT8)  # color2 -> code3
    C("c4u", np.array(4, np.uint8), TP.UINT8)  # color3 -> code4
    nodes.append(helper.make_node("Where", ["ingrid", "c1", "c0"], ["bg"], name="bg"))
    nodes.append(helper.make_node("Where", ["path", "c9", "bg"], ["M0"], name="M0"))
    nodes.append(helper.make_node("Where", ["m2", "c3u", "M0"], ["M1"], name="M1"))
    nodes.append(helper.make_node("Where", ["m3", "c4u", "M1"], ["idx"], name="idx"))

    C("rng", np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1), TP.UINT8)
    nodes.append(helper.make_node("Equal", ["idx", "rng"], ["output"], name="output"))

    graph = helper.make_graph(
        nodes, "cw2_246",
        [helper.make_tensor_value_info("input", TP.FLOAT, [1, 10, H, W])],
        [helper.make_tensor_value_info("output", TP.BOOL, [1, 10, H, W])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    m.ir_version = 7
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "task246.onnx")
    onnx.save(m, path)
    return path


if __name__ == "__main__":
    print("wrote", build())
