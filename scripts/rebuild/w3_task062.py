#!/usr/bin/env python
"""task062 minimal ONNX rebuild (beat current cost 26096, pts 14.83).

Rule (VERIFIED 267/267 in numpy, incl. an exact graph simulation): grid is fixed
10x10. There is one colored object (the unique nonzero color != 2) and a
contiguous line of 2-markers sitting exactly adjacent (gap 1) to ONE side of the
object's bounding box (N/S/E/W). Reflect the object across the seam between the
object's edge on that side and the marker line; the markers take the object
color; output = union(object, mirror) painted in the object color, all other
cells = 3.  (The object color is never 3.)

Reflection via an anti-diagonal matrix (idx = arange(10), ij[i,j] = i+j):
  R(s)[i,j] = 1 iff i+j == s  reflects a coordinate c -> s-c.
  COLUMN reflection (marker E/W):  M = O @ R(s_col)
  ROW    reflection (marker N/S):  M = R(s_row) @ O
  Marker shares a single column (E/W) or single row (N/S):
     s_col = 2*mc - sign(mc - obj_center_col)   (mc = marker column)
     s_row = 2*mr - sign(mr - obj_center_row)   (mr = marker row)
  Orientation: COLUMN reflection iff marker is horizontally outside the object
  bbox (mc < c0 or mc > c1); else ROW reflection.  One Where selects M.

Cheap input read (no value-grid Conv): inside the fixed 10x10 grid every cell is
ch0, ch2(marker) or the object color, so the OBJECT mask is  O = 1 - ch0 - ch2
(two channel slices).  The marker mask is ch2.  The object COLOR is recovered
from per-channel pixel counts cnt = ReduceSum(input, [0,2,3]): the only channel
in {1,3,4,5,6,7,8,9} with cnt>0 is the object, so oc = max(idxkeep * (cnt>0))
with idxkeep = [0,1,0,3,4,5,6,7,8,9].

Graph (opset 12, all intermediates <= 10x10 or (1,1,30,30) uint8):
  cnt = ReduceSum(input,[0,2,3]) ; oc = ReduceMax(idxkeep * (cnt>0))
  ch0,ch2 = Slice10x10(input)   ; O = 1-ch0-ch2 (fp16) ; Twf = ch2 (fp16)
  col/row max projections -> bbox edges c0,c1,r0,r1 and mc,mr
  s_col,s_row scalars ; Rcol=Equal(ij,s_col), Rrow=Equal(ij,s_row) (fp16)
  Mc=O@Rcol ; Mr=Rrow@O ; vert ; M=Where(vert,Mc,Mr)
  U=Greater(O+M,0) ; G=Where(U, oc8, 3) (uint8 10x10)
  Gp=Pad(G(1,1,10,10)->(1,1,30,30), 255) ; output=Equal(Gp, [0..9] uint8)
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w3/task062.onnx'
TASK = 62
N = 10  # fixed grid size


def build():
    H = TensorProto.FLOAT16
    idx = np.arange(N, dtype=np.float16)                               # (10,)
    ij = (idx.reshape(N, 1) + idx.reshape(1, N)).astype(np.float16)    # (10,10)
    idxkeep = np.array([0, 1, 0, 3, 4, 5, 6, 7, 8, 9], np.float32)     # exclude ch0,ch2

    init = [
        # channel slices of the 10x10 grid
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "s0"),  # ch0 start
        numpy_helper.from_array(np.array([1, N, N], np.int64), "e0"),
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "s2"),  # ch2 start
        numpy_helper.from_array(np.array([3, N, N], np.int64), "e2"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        # object-color recovery
        numpy_helper.from_array(idxkeep, "idxkeep"),                   # (10,) fp32
        numpy_helper.from_array(np.float32(0.0), "zf"),
        # masks / arithmetic constants (fp16)
        numpy_helper.from_array(np.float16(1.0), "one"),
        numpy_helper.from_array(np.float16(0.0), "zero"),
        numpy_helper.from_array(np.float16(2.0), "two"),
        numpy_helper.from_array(np.float16(0.5), "half"),
        numpy_helper.from_array(np.float16(99.0), "big"),
        numpy_helper.from_array(np.float16(-99.0), "neg"),
        numpy_helper.from_array(idx, "iflat"),                         # (10,) fp16
        numpy_helper.from_array(ij, "ij"),                             # (10,10) fp16
        # reshape / pad / decode
        numpy_helper.from_array(np.array([N, N], np.int64), "rs2"),    # -> (10,10)
        numpy_helper.from_array(np.array([1, 1, N, N], np.int64), "rs4"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N],
                                         np.int64), "pads"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(np.array(3, np.uint8), "three8"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng8"),
    ]

    nodes = [
        # ---- object color ----
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[0, 2, 3], keepdims=0),                  # (10,) fp32
        helper.make_node("Greater", ["cnt", "zf"], ["cntb"]),         # bool
        helper.make_node("Cast", ["cntb"], ["cntf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["idxkeep", "cntf"], ["ocv"]),
        helper.make_node("ReduceMax", ["ocv"], ["ocf"], keepdims=0),  # fp32 scalar
        helper.make_node("Cast", ["ocf"], ["oc8"], to=TensorProto.UINT8),
        # ---- masks ----
        helper.make_node("Slice", ["input", "s0", "e0", "ax"], ["ch0"]),  # (1,1,10,10)
        helper.make_node("Slice", ["input", "s2", "e2", "ax"], ["ch2"]),
        helper.make_node("Cast", ["ch0"], ["ch0c"], to=H),           # (1,1,10,10) fp16
        helper.make_node("Cast", ["ch2"], ["ch2c"], to=H),
        helper.make_node("Reshape", ["ch0c", "rs2"], ["ch0h"]),      # (10,10) fp16
        helper.make_node("Reshape", ["ch2c", "rs2"], ["Twf"]),
        helper.make_node("Sub", ["one", "ch0h"], ["t1"]),
        helper.make_node("Sub", ["t1", "Twf"], ["O"]),                # object mask fp16
        # ---- projections / edges ----
        helper.make_node("ReduceMax", ["O"], ["colsO"], axes=[0], keepdims=0),
        helper.make_node("ReduceMax", ["O"], ["rowsO"], axes=[1], keepdims=0),
        helper.make_node("ReduceMax", ["Twf"], ["colsT"], axes=[0], keepdims=0),
        helper.make_node("ReduceMax", ["Twf"], ["rowsT"], axes=[1], keepdims=0),
        helper.make_node("Greater", ["colsO", "zero"], ["colsOb"]),
        helper.make_node("Greater", ["rowsO", "zero"], ["rowsOb"]),
        helper.make_node("Greater", ["colsT", "zero"], ["colsTb"]),
        helper.make_node("Greater", ["rowsT", "zero"], ["rowsTb"]),
        helper.make_node("Where", ["colsOb", "iflat", "big"], ["c0v"]),
        helper.make_node("ReduceMin", ["c0v"], ["c0"], keepdims=0),
        helper.make_node("Where", ["colsOb", "iflat", "neg"], ["c1v"]),
        helper.make_node("ReduceMax", ["c1v"], ["c1"], keepdims=0),
        helper.make_node("Where", ["rowsOb", "iflat", "big"], ["r0v"]),
        helper.make_node("ReduceMin", ["r0v"], ["r0"], keepdims=0),
        helper.make_node("Where", ["rowsOb", "iflat", "neg"], ["r1v"]),
        helper.make_node("ReduceMax", ["r1v"], ["r1"], keepdims=0),
        helper.make_node("Where", ["colsTb", "iflat", "neg"], ["mcv"]),
        helper.make_node("ReduceMax", ["mcv"], ["mc"], keepdims=0),
        helper.make_node("Where", ["rowsTb", "iflat", "neg"], ["mrv"]),
        helper.make_node("ReduceMax", ["mrv"], ["mr"], keepdims=0),
        # ---- seam scalars ----
        helper.make_node("Add", ["c0", "c1"], ["csum"]),
        helper.make_node("Mul", ["csum", "half"], ["occ"]),
        helper.make_node("Add", ["r0", "r1"], ["rsum"]),
        helper.make_node("Mul", ["rsum", "half"], ["orr"]),
        helper.make_node("Sub", ["mc", "occ"], ["dcol"]),
        helper.make_node("Sign", ["dcol"], ["sgc"]),
        helper.make_node("Mul", ["mc", "two"], ["mc2"]),
        helper.make_node("Sub", ["mc2", "sgc"], ["s_col"]),
        helper.make_node("Sub", ["mr", "orr"], ["drow"]),
        helper.make_node("Sign", ["drow"], ["sgr"]),
        helper.make_node("Mul", ["mr", "two"], ["mr2"]),
        helper.make_node("Sub", ["mr2", "sgr"], ["s_row"]),
        # ---- reflection matrices / mirrors ----
        helper.make_node("Equal", ["ij", "s_col"], ["Rcolb"]),
        helper.make_node("Cast", ["Rcolb"], ["Rcol"], to=H),
        helper.make_node("Equal", ["ij", "s_row"], ["Rrowb"]),
        helper.make_node("Cast", ["Rrowb"], ["Rrow"], to=H),
        helper.make_node("MatMul", ["O", "Rcol"], ["Mc"]),
        helper.make_node("MatMul", ["Rrow", "O"], ["Mr"]),
        helper.make_node("Less", ["mc", "c0"], ["mlt"]),
        helper.make_node("Greater", ["mc", "c1"], ["mgt"]),
        helper.make_node("Or", ["mlt", "mgt"], ["vert"]),
        helper.make_node("Where", ["vert", "Mc", "Mr"], ["M"]),
        # ---- union -> value grid -> decode ----
        helper.make_node("Add", ["O", "M"], ["OM"]),
        helper.make_node("Greater", ["OM", "zero"], ["U"]),
        helper.make_node("Where", ["U", "oc8", "three8"], ["G"]),     # (10,10) uint8
        helper.make_node("Reshape", ["G", "rs4"], ["G4"]),
        helper.make_node("Pad", ["G4", "pads", "sent"], ["Gp"]),      # (1,1,30,30) uint8
        helper.make_node("Equal", ["Gp", "rng8"], ["output"]),        # (1,10,30,30) bool
    ]

    graph = helper.make_graph(
        nodes, "task062",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={cost} points={points}')
    return wrong, mem, params, points


if __name__ == '__main__':
    main()
