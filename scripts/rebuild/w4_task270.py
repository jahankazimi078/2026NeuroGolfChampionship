#!/usr/bin/env python3
"""Task 270 minimal rebuild: directional cross arms around two markers.

Rule (verified 266/266 in numpy): every grid has exactly one marker `1` and one
marker `2`, plus scattered noise cells of colors 7 and 3.  Output keeps each
marker and draws a single arm cell of the *paired* color (1<->7, 2<->3) in each
of the 4 orthogonal directions in which a same-paired-color cell exists somewhere
along that ray from the marker.  Scattered input noise is removed; arms never
overlap each other or a marker (verified across all examples).

Lean vector construction.  The marker is a single point, so everything reduces
to 30-vectors / scalars.  Pairs are batched on axis 1 (B=2): index 0 ->
marker1/color7, index 1 -> marker2/color3.  All tensors keep a leading
(1,2,...) layout so no Squeeze of the color field is needed.
  Cch  = input channels [7,3]            (1,2,30,30)  color field  (only dense one)
  row  = sum over width  of marker chans  (1,2,30)     one-hot marker row
  col  = sum over height of marker chans  (1,2,30)     one-hot marker col
  Ccol = Cch @ col   (marker column of the color field)        (1,2,30)
  Crow = row @ Cch   (marker row of the color field)           (1,2,30)
  below/above presence = ( Ccol . cumsum(row) ) > 0            scalar per pair
  right/left presence   = ( Crow . cumsum(col) ) > 0
    exclusive prefix / reverse-prefix sums of the marker one-hot mark the cells
    strictly before / after the marker along that axis (no weight matrices).
  vrow = below*shift(row,+1) + above*shift(row,-1)             (1,2,30)
  vcol = right*shift(col,+1) + left*shift(col,-1)
  arm map = outer(vrow,col) + outer(row,vcol) > 0              (1,2,30,30)
  marker map = outer(row,col)                                   (1,2,30,30)
Label = sum_pair( arm*color7/3 + marker*1/2 )  (all spatially disjoint).  Cells
outside the real grid (present = sum over all channels == 0) become sentinel 255.
Output = Equal(label,[0..9]) -> (1,10,30,30) bool (output tensor is FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task270.onnx"
TASK = 270
FP = TensorProto.FLOAT16
NPFP = np.float16
N = 30


def shift_nodes(src, name, k):
    """Shift a (1,2,30) tensor by k along the last axis (zero-filled)."""
    pads = [0, 0, max(k, 0), 0, 0, max(-k, 0)]   # rank-3 pad [b..,a..]
    s = max(-k, 0)
    inits = [
        numpy_helper.from_array(np.array(pads, np.int64), name + "_p"),
        numpy_helper.from_array(np.array([s], np.int64), name + "_st"),
        numpy_helper.from_array(np.array([s + N], np.int64), name + "_en"),
        numpy_helper.from_array(np.array([2], np.int64), name + "_ax"),
    ]
    nodes = [
        helper.make_node("Pad", [src, name + "_p"], [name + "_pd"]),
        helper.make_node(
            "Slice", [name + "_pd", name + "_st", name + "_en", name + "_ax"],
            [name]),
    ]
    return inits, nodes


def build():
    init = [
        numpy_helper.from_array(np.array([7, 3], np.int64), "cpos"),
        numpy_helper.from_array(np.array([1, 2], np.int64), "mpos"),
        numpy_helper.from_array(np.array(2, np.int64), "cax"),  # cumsum axis
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array([1, 1, 30, 6], np.int64), "sh_L6"),
        numpy_helper.from_array(np.array([1, 1, 6, 30], np.int64), "sh_R6"),
        numpy_helper.from_array(np.array(0, NPFP), "zero"),
        numpy_helper.from_array(np.array([1, 3], np.int64), "ax13"),
        numpy_helper.from_array(np.array([1, 2], np.int64), "ax12"),
        numpy_helper.from_array(np.array(255, NPFP), "sent"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.ones((1, 1, 30, 1), NPFP), "onesL"),
        numpy_helper.from_array(np.ones((1, 1, 1, 30), NPFP), "onesR"),
        # per-pair colors for arm (7,3) and markers (1,2), applied to (1,2,30)
        numpy_helper.from_array(np.array([7, 3], NPFP).reshape(1, 2, 1), "cw1"),
        numpy_helper.from_array(np.array([1, 2], NPFP).reshape(1, 2, 1), "mw1"),
        numpy_helper.from_array(
            np.arange(10, dtype=NPFP).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # color field stays fp32 (the gather output); only its tiny marker-row /
        # marker-column slices are cast to fp16, so no dense fp16 copy is made.
        helper.make_node("Gather", ["input", "cpos"], ["Cf"], axis=1),  # fp32
        # marker row/col one-hots straight from reduced input (no dense marker)
        helper.make_node("ReduceSum", ["input", "ax3"], ["rowAll"],
                         keepdims=0),                            # (1,10,30) fp32
        helper.make_node("ReduceSum", ["input", "ax2"], ["colAll"],
                         keepdims=0),                            # (1,10,30) fp32
        helper.make_node("Gather", ["rowAll", "mpos"], ["rowf"], axis=1),  # fp32
        helper.make_node("Gather", ["colAll", "mpos"], ["colf"], axis=1),
        helper.make_node("Cast", ["rowf"], ["row"], to=FP),     # (1,2,30) fp16
        helper.make_node("Cast", ["colf"], ["col"], to=FP),
        # color values along marker column / row (fp32 matmul on Cf, then cast)
        helper.make_node("Unsqueeze", ["colf", "ax3"], ["colCf"]),  # (1,2,30,1)
        helper.make_node("MatMul", ["Cf", "colCf"], ["CcolM"]),     # (1,2,30,1)
        helper.make_node("Squeeze", ["CcolM", "ax3"], ["Ccolf"]),   # (1,2,30) fp32
        helper.make_node("Cast", ["Ccolf"], ["Ccol"], to=FP),
        helper.make_node("Unsqueeze", ["rowf", "ax2"], ["rowRf"]),  # (1,2,1,30)
        helper.make_node("MatMul", ["rowRf", "Cf"], ["CrowM"]),     # (1,2,1,30)
        helper.make_node("Squeeze", ["CrowM", "ax2"], ["Crowf"]),
        helper.make_node("Cast", ["Crowf"], ["Crow"], to=FP),
        # ray-direction marks via cumulative sums (no triangular weight matrices):
        # rU[j]=#markers before j (exclusive prefix), rUT[j]=#markers after j.
        helper.make_node("CumSum", ["row", "cax"], ["rU"],
                         exclusive=1, reverse=0),
        helper.make_node("CumSum", ["row", "cax"], ["rUT"],
                         exclusive=1, reverse=1),
        helper.make_node("CumSum", ["col", "cax"], ["cU"],
                         exclusive=1, reverse=0),
        helper.make_node("CumSum", ["col", "cax"], ["cUT"],
                         exclusive=1, reverse=1),
        helper.make_node("Mul", ["Ccol", "rU"], ["pb0"]),
        helper.make_node("Mul", ["Ccol", "rUT"], ["pa0"]),
        helper.make_node("Mul", ["Crow", "cU"], ["pr0"]),
        helper.make_node("Mul", ["Crow", "cUT"], ["pl0"]),
        helper.make_node("ReduceSum", ["pb0", "ax2"], ["sb"], keepdims=1),
        helper.make_node("ReduceSum", ["pa0", "ax2"], ["sa"], keepdims=1),
        helper.make_node("ReduceSum", ["pr0", "ax2"], ["sr"], keepdims=1),
        helper.make_node("ReduceSum", ["pl0", "ax2"], ["sl"], keepdims=1),
        helper.make_node("Greater", ["sb", "zero"], ["bb0"]),
        helper.make_node("Greater", ["sa", "zero"], ["ba0"]),
        helper.make_node("Greater", ["sr", "zero"], ["br0"]),
        helper.make_node("Greater", ["sl", "zero"], ["bl0"]),
        helper.make_node("Cast", ["bb0"], ["bb"], to=FP),   # (1,2,1)
        helper.make_node("Cast", ["ba0"], ["ba"], to=FP),
        helper.make_node("Cast", ["br0"], ["brr"], to=FP),
        helper.make_node("Cast", ["bl0"], ["bl"], to=FP),
    ]
    for src, nm, k in [("row", "rd", 1), ("row", "ru", -1),
                       ("col", "cr", 1), ("col", "cl", -1)]:
        i2, n2 = shift_nodes(src, nm, k)
        init += i2
        nodes += n2
    nodes += [
        # arm presence vectors, pre-colored by the paired arm color (cw1=(1,2,1))
        helper.make_node("Mul", ["bb", "rd"], ["mrd"]),
        helper.make_node("Mul", ["ba", "ru"], ["mru"]),
        helper.make_node("Add", ["mrd", "mru"], ["vrow0"]),     # (1,2,30) 0/1
        helper.make_node("Mul", ["vrow0", "cw1"], ["vrow"]),    # colored
        helper.make_node("Mul", ["brr", "cr"], ["mcr"]),
        helper.make_node("Mul", ["bl", "cl"], ["mcl"]),
        helper.make_node("Add", ["mcr", "mcl"], ["vcol0"]),
        helper.make_node("Mul", ["vcol0", "cw1"], ["vcol"]),
        # marker row pre-colored by marker color
        helper.make_node("Mul", ["row", "mw1"], ["crow"]),     # (1,2,30)
        # Build Left (1,2,30,3) = [vrow|row|crow] and Right (1,2,3,30) =
        # [col;vcol;col]; one batched MatMul yields the sum of the three
        # disjoint outer products (vert arm + horiz arm + marker).
        helper.make_node("Unsqueeze", ["vrow", "ax3"], ["L0"]),  # (1,2,30,1)
        helper.make_node("Unsqueeze", ["row", "ax3"], ["L1"]),
        helper.make_node("Unsqueeze", ["crow", "ax3"], ["L2"]),
        helper.make_node("Concat", ["L0", "L1", "L2"], ["L"], axis=3),  # (1,2,30,3)
        helper.make_node("Unsqueeze", ["col", "ax2"], ["R0"]),   # (1,2,1,30)
        helper.make_node("Unsqueeze", ["vcol", "ax2"], ["R1"]),
        helper.make_node("Concat", ["R0", "R1", "R0"], ["R"], axis=2),  # (1,2,3,30)
        # collapse pair+term into one contraction axis (6 = 2 pairs x 3 terms)
        helper.make_node("Transpose", ["L"], ["Lt"], perm=[0, 2, 1, 3]),  # (1,30,2,3)
        helper.make_node("Reshape", ["Lt", "sh_L6"], ["L6"]),    # (1,1,30,6)
        helper.make_node("Reshape", ["R", "sh_R6"], ["R6"]),     # (1,1,6,30)
        # Two extra rank-1 sentinel terms fold the pad mask into the SAME MatMul:
        #   notRow[r]=255 if row r is empty (out of grid) else 0  -> term notRow(x)1
        #   notCol[c]=255 if col c is empty                       -> term 1(x)notCol
        # so pad cells get label >= 255 (matches no channel) while in-grid cells
        # keep their arm/marker/0 label.  No separate present/Where tensors.
        helper.make_node("ReduceSum", ["rowAll", "ax1"], ["rowAnyf"],
                         keepdims=0),                              # (1,30) fp32
        helper.make_node("ReduceSum", ["colAll", "ax1"], ["colAnyf"], keepdims=0),
        helper.make_node("Less", ["rowAnyf", "half"], ["notRb"]),   # empty row?
        helper.make_node("Less", ["colAnyf", "half"], ["notCb"]),
        helper.make_node("Cast", ["notRb"], ["notR1"], to=FP),
        helper.make_node("Cast", ["notCb"], ["notC1"], to=FP),
        helper.make_node("Mul", ["notR1", "sent"], ["notR"]),       # (1,30) 0/255
        helper.make_node("Mul", ["notC1", "sent"], ["notC"]),
        helper.make_node("Unsqueeze", ["notR", "ax13"], ["notRB"]),  # (1,1,30,1)
        helper.make_node("Unsqueeze", ["notC", "ax12"], ["notCB"]),  # (1,1,1,30)
        helper.make_node("Concat", ["notRB", "onesL"], ["Lex"], axis=3),  # (1,1,30,2)
        helper.make_node("Concat", ["onesR", "notCB"], ["Rex"], axis=2),  # (1,1,2,30)
        helper.make_node("Concat", ["L6", "Lex"], ["L8"], axis=3),  # (1,1,30,8)
        helper.make_node("Concat", ["R6", "Rex"], ["R8"], axis=2),  # (1,1,8,30)
        helper.make_node("MatMul", ["L8", "R8"], ["label"]),       # (1,1,30,30)
        helper.make_node("Equal", ["label", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t270_cross_arms",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 14)])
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
