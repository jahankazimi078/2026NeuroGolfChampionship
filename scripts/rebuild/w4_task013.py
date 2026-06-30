#!/usr/bin/env python3
"""Task 013 minimal rebuild: two border seeds -> alternating full stripes.

Rule (verified 267/267 in numpy): the input has exactly two colored cells, both
on the grid border. If both lie on the left/right column borders the output is
horizontal full-row stripes; otherwise (both on top/bottom rows) vertical
full-column stripes. Along the stripe axis the two stripe positions are p1<p2
with colors a1,a2 and gap=p2-p1; stripes appear at p1, p1+gap, p1+2gap,... to
the grid edge, alternating a1,a2,a1,a2,... Cells outside the grid stay bg(0).

Tensor pipeline (opset 12). Math in float32; final Equal -> bool output
(graph output tensor is FREE). Profiles built for both axes; orientation flag
pv selects which broadcasts.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task013.onnx"
TASK = 13
BIG = 1000.0


def build():
    rng = np.arange(30, dtype=np.float32)
    init = [
        numpy_helper.from_array(rng, "rng30"),
        numpy_helper.from_array(np.array(BIG, np.float32), "big"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([30], np.int64), "e30"),
        numpy_helper.from_array(np.array([0, 1], np.int64), "pad01"),
        numpy_helper.from_array(np.array([30, 1], np.int64), "sh301"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "sh130"),
    ]

    nodes = []

    # The grid is always a full HxW rectangle, so present factorizes:
    # rowpresent[r] (30,) and colpresent[c] (30,) from input directly. This
    # avoids any (30,30) float present grid.
    nodes.append(helper.make_node("ReduceMax", ["input"], ["rowpresent"],
                                  axes=[0, 1, 3], keepdims=0))   # (30,)
    nodes.append(helper.make_node("ReduceMax", ["input"], ["colpresent"],
                                  axes=[0, 1, 2], keepdims=0))   # (30,)
    # colorgrid = sum ch*input via 1x1 Conv -> (1,1,30,30), then reduce per axis
    nodes.append(helper.make_node("Conv", ["input", "wcol"], ["colorgrid"]))
    init.append(numpy_helper.from_array(
        np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "wcol"))
    nodes.append(helper.make_node("ReduceSum", ["colorgrid"], ["rowcolor"],
                                  axes=[0, 1, 3], keepdims=0))   # (30,) over rows
    nodes.append(helper.make_node("ReduceSum", ["colorgrid"], ["colcolor"],
                                  axes=[0, 1, 2], keepdims=0))   # (30,) over cols
    nodes.append(helper.make_node("Greater", ["rowcolor", "zero"], ["rmb"]))
    nodes.append(helper.make_node("Cast", ["rmb"], ["rowmask"],
                                  to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Greater", ["colcolor", "zero"], ["cmb"]))
    nodes.append(helper.make_node("Cast", ["cmb"], ["colmask"],
                                  to=TensorProto.FLOAT))

    # orientation flag pv (colpresent computed above)
    nodes.append(helper.make_node("Slice",
                                  ["colpresent", "s1", "e30", "ax0"],
                                  ["cps_tail"]))
    nodes.append(helper.make_node("Pad", ["cps_tail", "pad01", "zero"],
                                  ["cps_left"]))
    nodes.append(helper.make_node("Greater", ["rng30", "zero"], ["rgt0"]))
    nodes.append(helper.make_node("Cast", ["rgt0"], ["rgt0f"],
                                  to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Mul", ["colpresent", "cps_left"],
                                  ["int_a"]))
    nodes.append(helper.make_node("Mul", ["int_a", "rgt0f"], ["interior"]))
    nodes.append(helper.make_node("Mul", ["colmask", "interior"],
                                  ["int_pts"]))
    nodes.append(helper.make_node("ReduceSum", ["int_pts"], ["int_sum"],
                                  axes=[0], keepdims=0))
    nodes.append(helper.make_node("Equal", ["int_sum", "zero"], ["pv"]))

    def profile(mask, color, tag):
        nodes.append(helper.make_node("Sub", ["one", mask], [f"im_{tag}"]))
        nodes.append(helper.make_node("Mul", [f"im_{tag}", "big"],
                                      [f"imb_{tag}"]))
        nodes.append(helper.make_node("Mul", ["rng30", mask], [f"rm_{tag}"]))
        nodes.append(helper.make_node("Add", [f"rm_{tag}", f"imb_{tag}"],
                                      [f"pcand_{tag}"]))
        nodes.append(helper.make_node("ReduceMin", [f"pcand_{tag}"],
                                      [f"p1_{tag}"], axes=[0], keepdims=0))
        nodes.append(helper.make_node("ReduceMax", [f"rm_{tag}"],
                                      [f"p2_{tag}"], axes=[0], keepdims=0))
        nodes.append(helper.make_node("Sub", [f"p2_{tag}", f"p1_{tag}"],
                                      [f"gap_{tag}"]))
        nodes.append(helper.make_node("Equal", ["rng30", f"p1_{tag}"],
                                      [f"e1_{tag}"]))
        nodes.append(helper.make_node("Cast", [f"e1_{tag}"], [f"e1f_{tag}"],
                                      to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Mul", [color, f"e1f_{tag}"],
                                      [f"ca1_{tag}"]))
        nodes.append(helper.make_node("ReduceSum", [f"ca1_{tag}"],
                                      [f"a1_{tag}"], axes=[0], keepdims=0))
        nodes.append(helper.make_node("Equal", ["rng30", f"p2_{tag}"],
                                      [f"e2_{tag}"]))
        nodes.append(helper.make_node("Cast", [f"e2_{tag}"], [f"e2f_{tag}"],
                                      to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Mul", [color, f"e2f_{tag}"],
                                      [f"ca2_{tag}"]))
        nodes.append(helper.make_node("ReduceSum", [f"ca2_{tag}"],
                                      [f"a2_{tag}"], axes=[0], keepdims=0))
        nodes.append(helper.make_node("Sub", ["rng30", f"p1_{tag}"],
                                      [f"dd_{tag}"]))
        nodes.append(helper.make_node("Div", [f"dd_{tag}", f"gap_{tag}"],
                                      [f"qd_{tag}"]))
        nodes.append(helper.make_node("Floor", [f"qd_{tag}"], [f"q_{tag}"]))
        nodes.append(helper.make_node("Mul", [f"q_{tag}", f"gap_{tag}"],
                                      [f"qg_{tag}"]))
        nodes.append(helper.make_node("Sub", [f"dd_{tag}", f"qg_{tag}"],
                                      [f"rem_{tag}"]))
        nodes.append(helper.make_node("GreaterOrEqual",
                                      [f"dd_{tag}", "zero"], [f"ge_{tag}"]))
        nodes.append(helper.make_node("Equal", [f"rem_{tag}", "zero"],
                                      [f"r0_{tag}"]))
        nodes.append(helper.make_node("And", [f"ge_{tag}", f"r0_{tag}"],
                                      [f"hit_{tag}"]))
        nodes.append(helper.make_node("Div", [f"q_{tag}", "two"],
                                      [f"q2_{tag}"]))
        nodes.append(helper.make_node("Floor", [f"q2_{tag}"], [f"q2f_{tag}"]))
        nodes.append(helper.make_node("Mul", [f"q2f_{tag}", "two"],
                                      [f"q2g_{tag}"]))
        nodes.append(helper.make_node("Sub", [f"q_{tag}", f"q2g_{tag}"],
                                      [f"par_{tag}"]))
        nodes.append(helper.make_node("Equal", [f"par_{tag}", "zero"],
                                      [f"even_{tag}"]))
        nodes.append(helper.make_node("Where", [f"even_{tag}", f"a1_{tag}",
                                                f"a2_{tag}"], [f"col_{tag}"]))
        nodes.append(helper.make_node("Where", [f"hit_{tag}", f"col_{tag}",
                                                "zero"], [f"prof_{tag}"]))
        return f"prof_{tag}"

    profile("rowmask", "rowcolor", "R")
    profile("colmask", "colcolor", "C")

    # Fold orientation select at the (30,) level so only ONE (30,30) tensor is
    # materialized. Exactly one of the two profiles is "active": when pv use the
    # row profile broadcast down columns, else the col profile across rows.
    # zero the inactive profile, reshape to (30,1)/(1,30) and broadcast-add.
    nodes.append(helper.make_node("Where", ["pv", "prof_R", "zeros30"],
                                  ["rprof"]))
    nodes.append(helper.make_node("Where", ["pv", "zeros30", "prof_C"],
                                  ["cprof"]))
    init.append(numpy_helper.from_array(np.zeros(30, np.float32), "zeros30"))
    nodes.append(helper.make_node("Reshape", ["rprof", "sh301"], ["rp2"]))
    nodes.append(helper.make_node("Reshape", ["cprof", "sh130"], ["cp2"]))
    # broadcast-add in fp16 to halve the (30,30) intermediate cost
    nodes.append(helper.make_node("Cast", ["rp2"], ["rp2h"],
                                  to=TensorProto.FLOAT16))
    nodes.append(helper.make_node("Cast", ["cp2"], ["cp2h"],
                                  to=TensorProto.FLOAT16))
    nodes.append(helper.make_node("Add", ["rp2h", "cp2h"], ["sel"]))  # fp16
    nodes.append(helper.make_node("Cast", ["sel"], ["selu"],
                                  to=TensorProto.UINT8))
    # present mask factorized: presb[r,c] = rowpresent[r] AND colpresent[c]
    # kept as bool throughout so the (30,30) mask is only 900 bytes.
    nodes.append(helper.make_node("Cast", ["rowpresent"], ["rpb"],
                                  to=TensorProto.BOOL))
    nodes.append(helper.make_node("Cast", ["colpresent"], ["cpb"],
                                  to=TensorProto.BOOL))
    nodes.append(helper.make_node("Reshape", ["rpb", "sh301"], ["rpres2"]))
    nodes.append(helper.make_node("Reshape", ["cpb", "sh130"], ["cpres2"]))
    nodes.append(helper.make_node("And", ["rpres2", "cpres2"], ["presb"]))
    nodes.append(helper.make_node("Where", ["presb", "selu", "sent"],
                                  ["cgrid"]))
    init.append(numpy_helper.from_array(np.array(255, np.uint8), "sent"))

    # one-hot: reshape (1,1,30,30), Equal with onehotk(uint8) -> output bool
    init.append(numpy_helper.from_array(
        np.array([1, 1, 30, 30], np.int64), "sh1130"))
    nodes.append(helper.make_node("Reshape", ["cgrid", "sh1130"],
                                  ["cgrid4"]))
    nodes.append(helper.make_node("Equal", ["cgrid4", "onehotk8"], ["output"]))
    init.append(numpy_helper.from_array(
        np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "onehotk8"))

    graph = helper.make_graph(
        nodes, "t013_stripes",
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
