#!/usr/bin/env python3
"""Task 387 minimal rebuild: paired diagonal markers -> boxed dashed connectors.

Rule (verified 266/266 over train+test+arc-gen):
  Input has exactly 4 colored cells forming an axis-aligned rectangle: two
  colors A,B placed diagonally (A at TL&BR, B at TR&BL). Output:
   - 3x3 box at each marker: center keeps marker color Y, the 8 border cells take
     the OTHER color S-Y  (S=A+B).
   - color-5 dashes along the four edge lines between the boxes: on each
     marker-row / marker-col, in the gap strictly between the boxes, a cell is 5
     iff its distance to the NEAREST box is ODD (min(left,right) odd).
   - background inside grid is color 0; padding outside stays empty.

Build a single uint8 color-map M (1,1,30,30) -> output = Equal(M,[0..9]) (FREE).
The box / ring colors come from two 3x3 ones-Convs (fp16) over the marker-color
map and the marker mask.  The dash parity is computed from the four scalar
marker edge coordinates (ReduceMin/Max over masked index vectors) and tiny
1x30 / 30x1 index vectors, so there are NO 30x30 distance tensors. The map is
assembled with uint8 Where chains; intermediates are bool / uint8 (1 B).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task387.onnx"
TASK = 387
F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8
BOOL = TensorProto.BOOL


def build():
    colidx = np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30)
    rowidx = np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1)
    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "w_col"),
        numpy_helper.from_array(np.ones((1, 1, 3, 3), np.float16), "w_box"),
        numpy_helper.from_array(colidx, "colidx"),
        numpy_helper.from_array(rowidx, "rowidx"),
        numpy_helper.from_array(np.array(0.0, np.float16), "z16"),
        numpy_helper.from_array(np.array(0.0, np.float32), "z32"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one16"),
        numpy_helper.from_array(np.array(99.0, np.float16), "big16"),
        numpy_helper.from_array(np.array(-1.0, np.float16), "neg16"),
        numpy_helper.from_array(np.array(2, np.uint8), "two8"),
        numpy_helper.from_array(np.array(0, np.uint8), "z8"),
        numpy_helper.from_array(np.array(5, np.uint8), "five8"),
        numpy_helper.from_array(np.array(99, np.uint8), "sent8"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    n = []

    def C(inp, w, out, ks, pads):
        n.append(helper.make_node("Conv", [inp, w], [out],
                                  kernel_shape=ks, pads=pads))

    # ---- color map + masks ----
    C("input", "w_col", "cmap32", [1, 1], [0, 0, 0, 0])
    n.append(helper.make_node("Cast", ["cmap32"], ["cmapf"], to=F16))
    n.append(helper.make_node("Cast", ["cmap32"], ["cmapu"], to=U8))
    n.append(helper.make_node("ReduceSum", ["input"], ["present32"],
                              axes=[1], keepdims=1))
    n.append(helper.make_node("Greater", ["present32", "z32"], ["pres_b"]))
    n.append(helper.make_node("Greater", ["cmapf", "z16"], ["pts_b"]))
    n.append(helper.make_node("ReduceSum", ["cmapf"], ["csum"], keepdims=0))
    n.append(helper.make_node("Mul", ["csum", "half"], ["S"]))

    # ---- boxes / rings ----
    C("cmapf", "w_box", "valspread", [3, 3], [1, 1, 1, 1])
    # dbox = anywhere a marker color spread into a 3x3 box
    n.append(helper.make_node("Greater", ["valspread", "z16"], ["dbox_b"]))
    n.append(helper.make_node("Not", ["dbox_b"], ["nodbox_b"]))
    n.append(helper.make_node("Sub", ["S", "valspread"], ["otherv16"]))
    n.append(helper.make_node("Cast", ["otherv16"], ["otherv"], to=U8))

    # ---- marker row/col projections (bool) ----
    n.append(helper.make_node("ReduceMax", ["cmapf"], ["rowmaxf"],
                              axes=[3], keepdims=1))          # (1,1,30,1)
    n.append(helper.make_node("Greater", ["rowmaxf", "z16"], ["rowm_b"]))
    n.append(helper.make_node("ReduceMax", ["cmapf"], ["colmaxf"],
                              axes=[2], keepdims=1))          # (1,1,1,30)
    n.append(helper.make_node("Greater", ["colmaxf", "z16"], ["colm_b"]))

    # ---- scalar edge coordinates ----
    # c0 = min col with a marker ; c1 = max
    n.append(helper.make_node("Where", ["colm_b", "colidx", "big16"], ["cmin0"]))
    n.append(helper.make_node("ReduceMin", ["cmin0"], ["c0"], keepdims=0))
    n.append(helper.make_node("Where", ["colm_b", "colidx", "neg16"], ["cmax0"]))
    n.append(helper.make_node("ReduceMax", ["cmax0"], ["c1"], keepdims=0))
    n.append(helper.make_node("Where", ["rowm_b", "rowidx", "big16"], ["rmin0"]))
    n.append(helper.make_node("ReduceMin", ["rmin0"], ["r0"], keepdims=0))
    n.append(helper.make_node("Where", ["rowm_b", "rowidx", "neg16"], ["rmax0"]))
    n.append(helper.make_node("ReduceMax", ["rmax0"], ["r1"], keepdims=0))

    # ---- horizontal dash parity (1x30 vectors) ----
    n.append(helper.make_node("Add", ["c0", "one16"], ["c0p"]))
    n.append(helper.make_node("Sub", ["c1", "one16"], ["c1m"]))
    n.append(helper.make_node("Sub", ["colidx", "c0p"], ["dl"]))      # (1,1,1,30)
    n.append(helper.make_node("Sub", ["c1m", "colidx"], ["dr"]))
    n.append(helper.make_node("Min", ["dl", "dr"], ["mnh"]))
    n.append(helper.make_node("Cast", ["mnh"], ["mnh_u"], to=U8))     # gap>=1 only
    n.append(helper.make_node("Mod", ["mnh_u", "two8"], ["parh"]))
    n.append(helper.make_node("Greater", ["parh", "z8"], ["parh_b"]))
    # ---- vertical dash parity (30x1) ----
    n.append(helper.make_node("Add", ["r0", "one16"], ["r0p"]))
    n.append(helper.make_node("Sub", ["r1", "one16"], ["r1m"]))
    n.append(helper.make_node("Sub", ["rowidx", "r0p"], ["dt"]))
    n.append(helper.make_node("Sub", ["r1m", "rowidx"], ["db"]))
    n.append(helper.make_node("Min", ["dt", "db"], ["mnv"]))
    n.append(helper.make_node("Cast", ["mnv"], ["mnv_u"], to=U8))
    n.append(helper.make_node("Mod", ["mnv_u", "two8"], ["parv"]))
    n.append(helper.make_node("Greater", ["parv", "z8"], ["parv_b"]))

    # ---- seg masks (bool 30x30) ----
    # colrange = c0<=colidx<=c1 ; rowrange similar
    n.append(helper.make_node("GreaterOrEqual", ["colidx", "c0"], ["cge"]))
    n.append(helper.make_node("LessOrEqual", ["colidx", "c1"], ["cle"]))
    n.append(helper.make_node("And", ["cge", "cle"], ["colrng_b"]))
    n.append(helper.make_node("GreaterOrEqual", ["rowidx", "r0"], ["rge"]))
    n.append(helper.make_node("LessOrEqual", ["rowidx", "r1"], ["rle"]))
    n.append(helper.make_node("And", ["rge", "rle"], ["rowrng_b"]))
    n.append(helper.make_node("And", ["rowm_b", "colrng_b"], ["bandh_b"]))
    n.append(helper.make_node("And", ["bandh_b", "nodbox_b"], ["segh_b"]))
    n.append(helper.make_node("And", ["colm_b", "rowrng_b"], ["bandv_b"]))
    n.append(helper.make_node("And", ["bandv_b", "nodbox_b"], ["segv_b"]))
    # five = (segh & parh) | (segv & parv)
    n.append(helper.make_node("And", ["segh_b", "parh_b"], ["fh_b"]))
    n.append(helper.make_node("And", ["segv_b", "parv_b"], ["fv_b"]))
    n.append(helper.make_node("Or", ["fh_b", "fv_b"], ["five_b"]))

    # ---- assemble M (uint8) ----
    n.append(helper.make_node("Where", ["dbox_b", "otherv", "z8"], ["m1"]))
    n.append(helper.make_node("Where", ["pts_b", "cmapu", "m1"], ["m2"]))
    n.append(helper.make_node("Where", ["five_b", "five8", "m2"], ["m3"]))
    n.append(helper.make_node("Where", ["pres_b", "m3", "sent8"], ["M"]))
    n.append(helper.make_node("Equal", ["M", "rng"], ["output"]))

    graph = helper.make_graph(
        n, "t387",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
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
