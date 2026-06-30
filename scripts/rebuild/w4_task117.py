#!/usr/bin/env python3
"""Task 117 minimal rebuild: 4-fold reflection about an X-marker centre.

Rule (verified 265/265 in numpy): the input has two nonzero colours.  One
colour ("marker") forms an X (a centre cell plus its 4 diagonal neighbours =
exactly 5 cells); the other colour is a free "shape".  The output reflects the
whole content about the marker's centre across both axes (a 4-fold dihedral
fill).  The marker, symmetric about its own centre, maps onto itself; the shape
is copied into the other three quadrants.  Output grid size = input grid size;
cells outside the grid stay 0.

Marker-centre detection (unique across all 265 examples): the centre is the cell
whose 4 diagonal neighbours all share its colour AND whose colour occurs exactly
5 times in the grid (the X has 5 cells; accidental shape X-corners fail one test).

Graph (opset 12).  Colour grid carried as uint8 (1,1,30,30)=900 B each to keep
memory small; only the per-channel count test touches the 10-channel tensors
(as uint8, 9000 B).
  gi    = Conv(input, colorvec)            integer colour grid  (1,1,30,30)
  P     = ReduceSum(input, ch)             grid mask (1 in grid, 0 in pad)
  mark5 = ReduceSum( input_u8 * (cnt==5) ) cell-colour-count-is-5 mask
  diag  = 4 diagonal neighbours == centre (via padded slices) & centre!=0
  cm    = diag & mark5                     single 1 at marker centre
  cr,cc = centroid of cm                   centre coords (scalars)
  ridx  = where(0<=2cr-i<=29, 2cr-i, 30)   reflected row indices (len 30)
  cidx  = where(0<=2cc-i<=29, 2cc-i, 30)   reflected col indices (len 30)
  Xp    = Pad(gi -> (1,1,31,31), 0)        appended zero plane for OOB gathers
  res   = max(gi, flipRows, flipCols, flipBoth)
  V     = where(P>0, res, 255)             pad cells -> sentinel
  out   = Equal(V, colorvec_u8)            (1,10,30,30) bool  (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task117.onnx"
TASK = 117


def build():
    colorw = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # 1x1 conv wt

    init = [
        numpy_helper.from_array(colorw, "colorw"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "colvec8"),
        numpy_helper.from_array(np.arange(30, dtype=np.float32), "idxf"),
        numpy_helper.from_array(np.arange(30, dtype=np.int64), "ident"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(5, np.uint8), "five8"),
        numpy_helper.from_array(np.array(29.0, np.float32), "f29"),
        numpy_helper.from_array(np.array(30.0, np.float32), "f30"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        # sentinel border value (>9 so never equals a colour) for diag padding
        numpy_helper.from_array(np.array(200, np.uint8), "bord"),
        # pad amounts (begins(8) then ends(8) on N,C,H,W)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 1, 1], np.int64), "pad_end11"),
        # diagonal padding (1 cell each side) and slice axes
        numpy_helper.from_array(
            np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), "pad_all1"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "axhw"),
    ]
    # neighbour slices on the 32x32 grid gp1 (gi at gp1[1:31,1:31]); a cell's
    # (dr,dc) neighbour map = gp1[1+dr : 1+dr+30, 1+dc : 1+dc+30].
    def sl(dr, dc):
        return (np.array([1 + dr, 1 + dc], np.int64),
                np.array([1 + dr + 30, 1 + dc + 30], np.int64))
    neigh = {(-1, -1): "n_ul", (-1, 1): "n_ur", (1, -1): "n_dl", (1, 1): "n_dr"}
    for (dr, dc), nm in neigh.items():
        s, e = sl(dr, dc)
        init.append(numpy_helper.from_array(s, f"{nm}_s"))
        init.append(numpy_helper.from_array(e, f"{nm}_e"))

    nodes = [
        # integer colour grid (uint8), centre-nonzero mask
        helper.make_node("Conv", ["input", "colorw"], ["gif"]),
        helper.make_node("Cast", ["gif"], ["gi"], to=TensorProto.UINT8),

        # per-colour count map: cntv (10,) then Gather by label -> count at cell.
        helper.make_node("ReduceSum", ["input"], ["cntvf"],
                         axes=[0, 2, 3], keepdims=0),               # (10,) f32
        helper.make_node("Cast", ["cntvf"], ["cntv"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["gi"], ["lidx"], to=TensorProto.INT32),
        helper.make_node("Gather", ["cntv", "lidx"], ["ccm"], axis=0),  # uint8 (1,1,30,30)
        helper.make_node("Equal", ["ccm", "five8"], ["isfive"]),

        # marker-centre detection: 4 diagonal neighbours == centre colour.
        helper.make_node("Pad", ["gi", "pad_all1", "bord"], ["gp1"]),  # 32x32
        helper.make_node("Slice", ["gp1", "n_ul_s", "n_ul_e", "axhw"], ["nul"]),
        helper.make_node("Slice", ["gp1", "n_ur_s", "n_ur_e", "axhw"], ["nur"]),
        helper.make_node("Slice", ["gp1", "n_dl_s", "n_dl_e", "axhw"], ["ndl"]),
        helper.make_node("Slice", ["gp1", "n_dr_s", "n_dr_e", "axhw"], ["ndr"]),
        helper.make_node("Equal", ["nul", "gi"], ["eul"]),
        helper.make_node("Equal", ["nur", "gi"], ["eur"]),
        helper.make_node("Equal", ["ndl", "gi"], ["edl"]),
        helper.make_node("Equal", ["ndr", "gi"], ["edr"]),
        helper.make_node("And", ["eul", "eur"], ["d1"]),
        helper.make_node("And", ["edl", "edr"], ["d2"]),
        helper.make_node("And", ["d1", "d2"], ["diag"]),
        # combine: diagonals equal & colour count == 5 (count!=5 for bg, so the
        # centre is implicitly nonzero -> no separate test needed).
        helper.make_node("And", ["diag", "isfive"], ["cmb"]),  # bool (1,1,30,30)
        helper.make_node("Cast", ["cmb"], ["cm"], to=TensorProto.FLOAT),

        # centre coordinates
        helper.make_node("ReduceSum", ["cm"], ["rowmark"], axes=[3], keepdims=0),
        helper.make_node("ReduceSum", ["cm"], ["colmark"], axes=[2], keepdims=0),
        helper.make_node("Mul", ["rowmark", "idxf"], ["rw"]),
        helper.make_node("Mul", ["colmark", "idxf"], ["cw"]),
        helper.make_node("ReduceSum", ["rw"], ["cr"], keepdims=0),
        helper.make_node("ReduceSum", ["cw"], ["cc"], keepdims=0),
        helper.make_node("Mul", ["cr", "two"], ["twocr"]),
        helper.make_node("Mul", ["cc", "two"], ["twocc"]),

        # reflected index vectors
        helper.make_node("Sub", ["twocr", "idxf"], ["rraw"]),
        helper.make_node("Sub", ["twocc", "idxf"], ["craw"]),
        helper.make_node("GreaterOrEqual", ["rraw", "zero"], ["rge"]),
        helper.make_node("LessOrEqual", ["rraw", "f29"], ["rle"]),
        helper.make_node("And", ["rge", "rle"], ["rok"]),
        helper.make_node("Where", ["rok", "rraw", "f30"], ["rsel"]),
        helper.make_node("Cast", ["rsel"], ["ridx"], to=TensorProto.INT64),
        helper.make_node("GreaterOrEqual", ["craw", "zero"], ["cge"]),
        helper.make_node("LessOrEqual", ["craw", "f29"], ["cle"]),
        helper.make_node("And", ["cge", "cle"], ["cok"]),
        helper.make_node("Where", ["cok", "craw", "f30"], ["csel"]),
        helper.make_node("Cast", ["csel"], ["cidx"], to=TensorProto.INT64),

        # 4-fold reflection via gather on the padded grid (uint8)
        helper.make_node("Pad", ["gi", "pad_end11", "u0"], ["Xp"]),  # (1,1,31,31)
        helper.make_node("Gather", ["Xp", "ident"], ["colorig"], axis=3),  # 31x30
        helper.make_node("Gather", ["Xp", "cidx"], ["colflip"], axis=3),   # 31x30
        helper.make_node("Gather", ["colorig", "ridx"], ["fr"], axis=2),   # 30x30
        helper.make_node("Gather", ["colflip", "ident"], ["fc"], axis=2),  # 30x30
        helper.make_node("Gather", ["colflip", "ridx"], ["fb"], axis=2),   # 30x30
        helper.make_node("Max", ["gi", "fr", "fc", "fb"], ["res"]),

        # grid-presence mask: sum over channels (1 in-grid, 0 out-of-grid)
        helper.make_node("ReduceSum", ["input"], ["P"], axes=[1], keepdims=1),
        helper.make_node("Cast", ["P"], ["Pb"], to=TensorProto.BOOL),
        # out-of-grid cells -> sentinel 255 so no channel matches
        helper.make_node("Where", ["Pb", "res", "sent"], ["V"]),
        helper.make_node("Equal", ["V", "colvec8"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t117_reflect",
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
