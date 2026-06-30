#!/usr/bin/env python3
"""Task 174 rebuild: pick the most-symmetric object, crop to its bbox at origin.

Rule (verified 266/266 numpy): each 10x10 input contains exactly 3 colored
objects. For each object take its bounding-box binary shape and count its mirror
symmetry axes (horizontal + vertical, 0/1/2). Select the object with the MOST
symmetry axes (the max is unique among the three across all examples). Output =
that object's colored bbox subgrid, placed at the top-left origin.

Graph (opset 12) works on a (10,10,10) (=C,H,W) batched tensor (input sliced to
top-left 10x10, all inputs are <=10x10). Per-color bbox flip matrices are built
as (10,10,10) batched MatMul operands; symmetry is M==flip(M). The winning color
is argmax of axis-count (absent colors penalized). The winning object is shifted
to the origin with translation MatMuls (T[i,j]=1 iff j=i+min), and an extent
rectangle [0:h,0:w] supplies channel-0 (background) inside the cropped grid.
Final Cast to bool (output tensor is FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task174.onnx"
TASK = 174
G = 10


def build():
    C = 9  # colors 1..9 (channel 0 background excluded by slicing)
    iotaf = np.arange(G, dtype=np.float16)
    II = iotaf.reshape(1, 1, G, 1)
    JJ = iotaf.reshape(1, 1, 1, G)
    BIG = np.float16(100.0)

    init = [
        # slice input (1,10,30,30) -> (1,9,10,10): channels 1..10, H/W 0..10
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "sl_st"),
        numpy_helper.from_array(np.array([10, 10, 10], np.int64), "sl_en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_ax"),
        # constants
        numpy_helper.from_array(np.array(1.0, np.float16), "one"),
        numpy_helper.from_array(np.array(BIG, np.float16), "big"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(np.array(-0.5, np.float16), "negh"),
        # iota for 4D layout
        numpy_helper.from_array(iotaf.reshape(1, 1, G, 1), "iota_r"),
        numpy_helper.from_array(iotaf.reshape(1, 1, 1, G), "iota_c"),
        numpy_helper.from_array((II + JJ).astype(np.float16), "ipj"),  # (1,1,G,G)
        # translation helpers (G,G)
        numpy_helper.from_array(iotaf.reshape(G, 1), "col_i"),
        numpy_helper.from_array(iotaf.reshape(1, G), "col_j"),
        numpy_helper.from_array(np.array([1], np.int64), "shp1"),  # reshape scalar->(1,)
        # final pad (1,10,G,G)->(1,10,30,30): begins(4)+ends(4)
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pad_out"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
    ]

    nodes = []
    n = nodes.append

    # input -> M (1,9,G,G) fp16
    n(helper.make_node("Slice", ["input", "sl_st", "sl_en", "sl_ax"], ["xin"]))  # (1,9,10,10) fp32
    n(helper.make_node("Cast", ["xin"], ["M"], to=TensorProto.FLOAT16))           # (1,9,G,G)

    # row/col presence profiles
    n(helper.make_node("ReduceSum", ["M"], ["rsum"], axes=[3], keepdims=1))   # (1,9,G,1)
    n(helper.make_node("Greater", ["rsum", "zero"], ["rgt"]))
    n(helper.make_node("Cast", ["rgt"], ["rowp"], to=TensorProto.FLOAT16))    # (1,9,G,1)
    n(helper.make_node("ReduceSum", ["M"], ["csum"], axes=[2], keepdims=1))   # (1,9,1,G)
    n(helper.make_node("Greater", ["csum", "zero"], ["cgt"]))
    n(helper.make_node("Cast", ["cgt"], ["colp"], to=TensorProto.FLOAT16))    # (1,9,1,G)

    # r0=min(rowp*i+(1-rowp)*BIG); r1=max(rowp*i-(1-rowp)*BIG)
    n(helper.make_node("Mul", ["rowp", "iota_r"], ["rpos"]))      # (1,9,G,1)
    n(helper.make_node("Sub", ["one", "rowp"], ["rinv"]))
    n(helper.make_node("Mul", ["rinv", "big"], ["rpen"]))
    n(helper.make_node("Add", ["rpos", "rpen"], ["rmin_pre"]))
    n(helper.make_node("ReduceMin", ["rmin_pre"], ["r0"], axes=[2], keepdims=1))  # (1,9,1,1)
    n(helper.make_node("Sub", ["rpos", "rpen"], ["rmax_pre"]))
    n(helper.make_node("ReduceMax", ["rmax_pre"], ["r1"], axes=[2], keepdims=1))
    n(helper.make_node("Mul", ["colp", "iota_c"], ["cpos"]))      # (1,9,1,G)
    n(helper.make_node("Sub", ["one", "colp"], ["cinv"]))
    n(helper.make_node("Mul", ["cinv", "big"], ["cpen"]))
    n(helper.make_node("Add", ["cpos", "cpen"], ["cmin_pre"]))
    n(helper.make_node("ReduceMin", ["cmin_pre"], ["c0"], axes=[3], keepdims=1))
    n(helper.make_node("Sub", ["cpos", "cpen"], ["cmax_pre"]))
    n(helper.make_node("ReduceMax", ["cmax_pre"], ["c1"], axes=[3], keepdims=1))

    # flip matrices Frow[k,i,j]=1 iff i+j==r0+r1
    n(helper.make_node("Add", ["r0", "r1"], ["sr"]))             # (1,9,1,1)
    n(helper.make_node("Equal", ["ipj", "sr"], ["frb"]))        # (1,9,G,G) bool
    n(helper.make_node("Cast", ["frb"], ["Frow"], to=TensorProto.FLOAT16))
    n(helper.make_node("Add", ["c0", "c1"], ["sc"]))
    n(helper.make_node("Equal", ["ipj", "sc"], ["fcb"]))
    n(helper.make_node("Cast", ["fcb"], ["Fcol"], to=TensorProto.FLOAT16))

    # Mh=Frow@M ; Mv=M@Fcol (batched over (1,9))
    n(helper.make_node("MatMul", ["Frow", "M"], ["Mh"]))
    n(helper.make_node("MatMul", ["M", "Fcol"], ["Mv"]))
    n(helper.make_node("Sub", ["M", "Mh"], ["dh"]))
    n(helper.make_node("ReduceL1", ["dh"], ["dhs"], axes=[2, 3], keepdims=1))   # (1,9,1,1)
    n(helper.make_node("Less", ["dhs", "half"], ["hlt"]))
    n(helper.make_node("Cast", ["hlt"], ["hsym"], to=TensorProto.FLOAT16))
    n(helper.make_node("Sub", ["M", "Mv"], ["dv"]))
    n(helper.make_node("ReduceL1", ["dv"], ["dvs"], axes=[2, 3], keepdims=1))
    n(helper.make_node("Less", ["dvs", "half"], ["vlt"]))
    n(helper.make_node("Cast", ["vlt"], ["vsym"], to=TensorProto.FLOAT16))

    # presence per color
    n(helper.make_node("ReduceSum", ["M"], ["pres"], axes=[2, 3], keepdims=1))  # (1,9,1,1)
    n(helper.make_node("Greater", ["pres", "zero"], ["presb"]))
    n(helper.make_node("Cast", ["presb"], ["presf"], to=TensorProto.FLOAT16))
    # axes=(hsym+vsym)*presf+(presf-1)*BIG
    n(helper.make_node("Add", ["hsym", "vsym"], ["axsum"]))
    n(helper.make_node("Mul", ["axsum", "presf"], ["axA"]))
    n(helper.make_node("Sub", ["presf", "one"], ["presm1"]))
    n(helper.make_node("Mul", ["presm1", "big"], ["axB"]))
    n(helper.make_node("Add", ["axA", "axB"], ["axes"]))        # (1,9,1,1)

    # argmax over color axis(1) -> sel one-hot (1,9,1,1)
    n(helper.make_node("ReduceMax", ["axes"], ["axmax"], axes=[1], keepdims=1))  # (1,1,1,1)
    n(helper.make_node("Sub", ["axes", "axmax"], ["axd"]))
    n(helper.make_node("Greater", ["axd", "negh"], ["selb"]))
    n(helper.make_node("Cast", ["selb"], ["sel"], to=TensorProto.FLOAT16))      # (1,9,1,1)

    # winning scalars (reduce over color axis 1)
    n(helper.make_node("Mul", ["sel", "r0"], ["selr0"]))
    n(helper.make_node("ReduceSum", ["selr0"], ["wr0"], axes=[1], keepdims=1))  # (1,1,1,1)
    n(helper.make_node("Mul", ["sel", "c0"], ["selc0"]))
    n(helper.make_node("ReduceSum", ["selc0"], ["wc0"], axes=[1], keepdims=1))
    n(helper.make_node("Mul", ["sel", "r1"], ["selr1"]))
    n(helper.make_node("ReduceSum", ["selr1"], ["wr1"], axes=[1], keepdims=1))
    n(helper.make_node("Mul", ["sel", "c1"], ["selc1"]))
    n(helper.make_node("ReduceSum", ["selc1"], ["wc1"], axes=[1], keepdims=1))

    # winning binary mask: ReduceSum(sel*M, axis1) -> (1,1,G,G)
    n(helper.make_node("Mul", ["sel", "M"], ["wsel"]))           # (1,9,G,G)
    n(helper.make_node("ReduceSum", ["wsel"], ["Wmask"], axes=[1], keepdims=1))  # (1,1,G,G)

    # translation matrices (G,G); reshape winning scalars to (1,)
    n(helper.make_node("Reshape", ["wr0", "shp1"], ["wr0s"]))
    n(helper.make_node("Reshape", ["wc0", "shp1"], ["wc0s"]))
    n(helper.make_node("Add", ["col_i", "wr0s"], ["ci_w"]))     # (G,1)
    n(helper.make_node("Equal", ["ci_w", "col_j"], ["trb"]))    # (G,G)
    n(helper.make_node("Cast", ["trb"], ["Tr"], to=TensorProto.FLOAT16))
    n(helper.make_node("Add", ["col_j", "wc0s"], ["cj_w"]))     # (1,G)
    n(helper.make_node("Equal", ["col_i", "cj_w"], ["tcb"]))    # (G,G)
    n(helper.make_node("Cast", ["tcb"], ["Tc2"], to=TensorProto.FLOAT16))

    # shifted = Tr @ Wmask @ Tc2  (Wmask (1,1,G,G); Tr (G,G) broadcasts)
    n(helper.make_node("MatMul", ["Tr", "Wmask"], ["sh1"]))     # (1,1,G,G)
    n(helper.make_node("MatMul", ["sh1", "Tc2"], ["shifted"]))  # (1,1,G,G)

    # extent: h=wr1-wr0+1; w=wc1-wc0+1
    n(helper.make_node("Sub", ["wr1", "wr0"], ["hsub"]))
    n(helper.make_node("Add", ["hsub", "one"], ["hh"]))         # (1,1,1,1)
    n(helper.make_node("Sub", ["wc1", "wc0"], ["wsub"]))
    n(helper.make_node("Add", ["wsub", "one"], ["ww"]))
    n(helper.make_node("Reshape", ["hh", "shp1"], ["hhs"]))
    n(helper.make_node("Reshape", ["ww", "shp1"], ["wws"]))
    n(helper.make_node("Less", ["iota_r", "hhs"], ["rext_b"]))  # (1,1,G,1) bool
    n(helper.make_node("Less", ["iota_c", "wws"], ["cext_b"])) # (1,1,1,G) bool
    n(helper.make_node("And", ["rext_b", "cext_b"], ["extb"])) # (1,1,G,G) bool extent

    # shifted-as-bool (the winning object footprint at origin)
    n(helper.make_node("Greater", ["shifted", "half"], ["shb"]))   # (1,1,G,G) bool
    # object channels (colors 1..9): channel c fires iff selected color c AND footprint
    n(helper.make_node("And", ["selb", "shb"], ["objb"]))          # (1,9,G,G) bool
    # background channel0: inside extent AND not footprint
    n(helper.make_node("Not", ["shb"], ["notobjb"]))               # (1,1,G,G) bool
    n(helper.make_node("And", ["extb", "notobjb"], ["bgb"]))       # (1,1,G,G) bool
    # cast each to uint8, concat uint8 (avoids a (1,10,G,G) bool intermediate), pad
    n(helper.make_node("Cast", ["bgb"], ["bgu"], to=TensorProto.UINT8))   # (1,1,G,G)
    n(helper.make_node("Cast", ["objb"], ["obju"], to=TensorProto.UINT8)) # (1,9,G,G)
    n(helper.make_node("Concat", ["bgu", "obju"], ["fullu"], axis=1))     # (1,10,G,G) uint8
    n(helper.make_node("Pad", ["fullu", "pad_out", "u0"], ["output"]))    # (1,10,30,30) FREE

    graph = helper.make_graph(
        nodes, "t174_symmetry_select",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])],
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
