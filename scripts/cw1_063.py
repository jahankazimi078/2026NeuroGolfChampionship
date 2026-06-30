"""task063 conv-free rebuild attempt (clean-interior-line fill -> 3).

Rule (266/266): on 30x30 padded grid, fill a background cell with 3 iff it sits
on a clean interior row (nonzero-count==2) within a real column (colcnt>=2), or
on a clean interior col within a real row.

This builds the leanest index-based form to MEASURE whether conv-free beats the
current 7543-cost model. ArgMax forces an int64 (1,1,30,30)=7200B collapse, so
the floor is already near current cost; we measure and decide keep/replace.
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[1])
H = W = 30
CH = 10


def build():
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, CH, H, W])
    output_info = helper.make_tensor_value_info("output", TensorProto.BOOL, [1, CH, H, W])

    inits = [
        numpy_helper.from_array(np.array(2, dtype=np.int32), name="two"),
        numpy_helper.from_array(np.array(3, dtype=np.int32), name="three"),
        numpy_helper.from_array(np.array(2, dtype=np.int32), name="two_b"),
        numpy_helper.from_array(np.arange(CH, dtype=np.int32).reshape(1, CH, 1, 1), name="palette"),
    ]

    nodes = [
        helper.make_node("ArgMax", ["input"], ["idx64"], axis=1, keepdims=1),
        helper.make_node("Cast", ["idx64"], ["idx"], to=TensorProto.INT32),
        helper.make_node("Sign", ["idx"], ["nz"]),                     # 1 if nonzero
        helper.make_node("ReduceSum", ["nz"], ["rowcnt"], axes=[3], keepdims=1),
        helper.make_node("ReduceSum", ["nz"], ["colcnt"], axes=[2], keepdims=1),
        helper.make_node("Equal", ["rowcnt", "two"], ["cleanrow"]),
        helper.make_node("Equal", ["colcnt", "two_b"], ["cleancol"]),
        helper.make_node("Greater", ["rowcnt", "two"], ["bigrow"]),
        helper.make_node("Greater", ["colcnt", "two_b"], ["bigcol"]),
        helper.make_node("Or", ["cleanrow", "bigrow"], ["realrow"]),
        helper.make_node("Or", ["cleancol", "bigcol"], ["realcol"]),
        helper.make_node("And", ["cleanrow", "realcol"], ["line_a"]),
        helper.make_node("And", ["cleancol", "realrow"], ["line_b"]),
        helper.make_node("Or", ["line_a", "line_b"], ["line"]),
        helper.make_node("Cast", ["nz"], ["nzb"], to=TensorProto.BOOL),
        helper.make_node("Not", ["nzb"], ["isbg"]),
        helper.make_node("And", ["isbg", "line"], ["fill"]),
        helper.make_node("Where", ["fill", "three", "idx"], ["outidx"]),
        helper.make_node("Equal", ["outidx", "palette"], ["output"]),
    ]
    graph = helper.make_graph(nodes, "t063", [input_info], [output_info], inits)
    return helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 10)])


if __name__ == "__main__":
    m = build()
    out = f"{ROOT}/data/processed/campaign_w1_g/models/task063.onnx"
    onnx.save(m, out)
    print("saved", out)
