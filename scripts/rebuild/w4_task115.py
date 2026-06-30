#!/usr/bin/env python3
"""Task 115 minimal rebuild: ordered band colors.

Rule (verified 266/266 in numpy): the grid is partitioned into k in {3,4}
full-spanning colored bands, either vertical (stacked left->right) or
horizontal (stacked top->bottom). The output lists each band's color in
spatial order: a 1xk row for vertical bands, a kx1 column for horizontal
bands. Orientation is detected by comparing how "pure" columns are vs rows
(sum over columns of the per-column dominant-channel count vs the same over
rows). The bands use exactly the k distinct colors present, so the band-color
sequence is simply the present colors sorted by their centroid position along
the band axis (column centroid for row output, row centroid for column
output). Centroids are well separated (bands are wide) so ranking is robust.

Graph (opset 12):
  percol/perrow = ReduceSum(input) over rows / cols       -> (1,10,30) f32
  [cnt,wtcol]   = MatMul(percol, [ones|idx](30,2))        -> (1,10,2)
  [   ,wtrow]   = MatMul(perrow, [ones|idx](30,2))
  is_row        = (sum max-per-column) > (sum max-per-row)  (orientation)
  centroid      = (is_row*wtcol+iscol*wtrow)/cnt , +inf for absent colors
  rank[c]       = # present colors with smaller centroid (pairwise Less)
  M[c,j]        = relu(1-(j-rank)^2) * present              -> (10,4) one-hot
  block         = place M into row 0 (is_row) or col 0 (iscol) -> (1,10,4,4)
  output        = Cast(block>0 -> uint8) padded to (1,10,30,30)  (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task115.onnx"
TASK = 115
F16 = TensorProto.FLOAT16


def build():
    init = [
        numpy_helper.from_array(
            np.arange(30, dtype=np.float32).reshape(30, 1), "IDX"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one"),
        numpy_helper.from_array(np.array(1000.0, np.float16), "big"),
        numpy_helper.from_array(np.array(0.05, np.float16), "eps"),
        numpy_helper.from_array(np.array([10, 1], np.int64), "sh101"),
        numpy_helper.from_array(np.array([1, 10], np.int64), "sh110"),
        numpy_helper.from_array(np.array([1, 10, 1, 4], np.int64), "sh_row"),
        numpy_helper.from_array(np.array([1, 10, 4, 1], np.int64), "sh_col"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 3, 0], np.int64), "pad_row_b"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 0, 3], np.int64), "pad_col_b"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 26, 26], np.int64), "pad_final"),
        numpy_helper.from_array(np.array(False), "bfalse"),
        numpy_helper.from_array(
            np.arange(4, dtype=np.float16).reshape(1, 4), "jpos"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
    ]

    nodes = [
        # per-column / per-row channel counts (1,10,30) f32
        helper.make_node("ReduceSum", ["input", "ax2"], ["percol"],
                         keepdims=0),
        helper.make_node("ReduceSum", ["input", "ax3"], ["perrow"],
                         keepdims=0),
        # [cnt | wt] via MatMul with (30,2): (1,10,30)x(30,2) -> (1,10,2)
        # cnt (1,10,1) f32 and weighted positions via MatMul with idx (30,1)
        helper.make_node("ReduceSum", ["percol", "ax2"], ["cnt0"],
                         keepdims=1),                       # (1,10,1) f32
        helper.make_node("MatMul", ["percol", "IDX"], ["wtcol0"]),  # (1,10,1)
        helper.make_node("MatMul", ["perrow", "IDX"], ["wtrow0"]),
        helper.make_node("Cast", ["cnt0"], ["cnt"], to=F16),
        helper.make_node("Cast", ["wtcol0"], ["wtcol"], to=F16),
        helper.make_node("Cast", ["wtrow0"], ["wtrow"], to=F16),
        # orientation
        helper.make_node("ReduceMax", ["percol"], ["pcmax"],
                         axes=[1], keepdims=0),
        helper.make_node("ReduceSum", ["pcmax"], ["scol"], keepdims=0),
        helper.make_node("ReduceMax", ["perrow"], ["prmax"],
                         axes=[1], keepdims=0),
        helper.make_node("ReduceSum", ["prmax"], ["srow"], keepdims=0),
        # (scol/srow use default all-axes reduce; no axes input needed)
        helper.make_node("Greater", ["scol", "srow"], ["isrow_b"]),
        # selected weighted position (1,10,1) f16 via Where on orientation
        helper.make_node("Where", ["isrow_b", "wtcol", "wtrow"], ["wt"]),
        # present mask (1,10,1)
        helper.make_node("Greater", ["cnt", "half"], ["pres_b"]),
        # centroid = wt/cnt for present colors; absent forced to +big via Where
        # (absent cnt=0 gives 0/0=nan but Where discards it)
        helper.make_node("Div", ["wt", "cnt"], ["cen0"]),
        helper.make_node("Where", ["pres_b", "cen0", "big"], ["cen"]),  # (1,10,1)
        # pairwise rank
        helper.make_node("Reshape", ["cen", "sh101"], ["cen_col"]),  # (10,1)
        helper.make_node("Reshape", ["cen", "sh110"], ["cen_row"]),  # (1,10)
        helper.make_node("Sub", ["cen_row", "eps"], ["cen_re"]),
        helper.make_node("Less", ["cen_col", "cen_re"], ["less_b"]),  # (10,10)
        helper.make_node("Reshape", ["pres_b", "sh101"], ["presb_col"]),
        # absent colors have cen=+inf so never count; no presence mask needed
        helper.make_node("Cast", ["less_b"], ["less_p"], to=F16),
        helper.make_node("ReduceSum", ["less_p", "ax0"], ["rank"],
                         keepdims=1),                  # (1,10) f16, integer-valued
        # one-hot of rank via fp16 Equal: rank (10,1) == jpos (1,4)
        helper.make_node("Reshape", ["rank", "sh101"], ["rank16"]),  # (10,1)
        helper.make_node("Equal", ["rank16", "jpos"], ["eqm"]),    # (10,4) bool
        # present (10,1) bool & eq -> M_bool   (presb_col defined above)
        helper.make_node("And", ["eqm", "presb_col"], ["Mb"]),    # (10,4) bool
        # orientation masks at small (10,4) scale
        helper.make_node("Not", ["isrow_b"], ["iscol_b"]),
        helper.make_node("And", ["Mb", "isrow_b"], ["Mr"]),      # (10,4) bool
        helper.make_node("And", ["Mb", "iscol_b"], ["Mc"]),      # (10,4) bool
        helper.make_node("Reshape", ["Mr", "sh_row"], ["Mrow"]),  # (1,10,1,4)
        helper.make_node("Pad", ["Mrow", "pad_row_b", "bfalse"], ["Mrow_b"]),
        helper.make_node("Reshape", ["Mc", "sh_col"], ["Mcol"]),  # (1,10,4,1)
        helper.make_node("Pad", ["Mcol", "pad_col_b", "bfalse"], ["Mcol_b"]),
        helper.make_node("Or", ["Mrow_b", "Mcol_b"], ["block"]),  # (1,10,4,4)
        helper.make_node("Pad", ["block", "pad_final", "bfalse"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t115_bands",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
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
