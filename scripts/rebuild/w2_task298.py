#!/usr/bin/env python3
"""Task 298 minimal rebuild: concentric-ring color cycle (color-map family).

Rule (verified 267/267 in numpy): the grid is NxN (N in {6,8}) of concentric
uniform-color square rings. Let D[d] = color of the cell on the main diagonal at
(d,d), d=0..3 -- these are the ring colors outer->inner (cell (3,3) is the
innermost color for BOTH sizes: for 6x6 min(3,3,2,2)=2=innermost, for 8x8 it is
ring 3 = innermost). The transformation is a per-cell color permutation in which
every color is replaced by the color of the next-OUTER ring, with the outermost
color wrapping to the innermost: i.e. D[d] -> D[d-1] (cyclically over nr=N//2
rings).

Diagonal trick that makes ONE graph cover both sizes: the four ordered pairs
(in -> out) of the permutation matrix P (P[out, in] = 1) are exactly

    P = oh3 x oh0  +  oh0 x oh1  +  oh1 x oh2  +  oh2 x oh3      (outer products)

where oh_k = one-hot(D[k]) read from diagonal cell (k,k).
  - pair oh3 x oh0 : color D[0] (outermost) -> D[3] (= innermost, cell (3,3)) for
    BOTH sizes (6x6: cell(3,3)=D[2]=innermost; 8x8: cell(3,3)=D[3]=innermost).
  - the other three are the adjacent inner shifts.
For 6x6 the term oh2 x oh3 degenerates to a self-loop D[2]->D[2]; subtracting the
identity (P - I) kills it (the cell's true mapping is supplied by oh1 x oh2).
No ReLU/clip needed: the output is thresholded >0, so a self-loop entry driven to
0 simply does not fire, and every real mapping entry stays at 1.

Graph (opset 12), tiny fp16 intermediates, output = Einsum (FREE):
  d0..d3 = Slice(input, (k,k))                (1,10,1,1) f32, 4 nodes
  v0..v3 = Reshape -> (10,)                    f16-cast for the matmul tensors
  P = Sum of 4 Einsum outer products - I       (10,10) f16
  output = Einsum('oi,bihw->bohw', P, input)   (1,10,30,30) f32  (graph output, FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task298.onnx"
TASK = 298


def build():
    init = [
        # slice input[:,:,0:4,0:4] -> (1,10,4,4) (the 4x4 diagonal corner)
        numpy_helper.from_array(np.array([0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([4, 4], np.int64), "en"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        # roll-by-1 row reorder: OUTv[d] = M[(d-1) mod 4] = M[[3,0,1,2]]
        numpy_helper.from_array(np.array([3, 0, 1, 2], np.int64), "roll"),
        numpy_helper.from_array(np.eye(10, dtype=np.float32), "eye"),
    ]

    nodes = [
        # (1,10,4,4) corner = the 4 diagonal cells (k,k), k=0..3 (one Slice)
        helper.make_node("Slice", ["input", "st", "en", "ax23"], ["S"]),
        # M[d,c] = one-hot of diagonal color D[d] (rows = ring colors outer->inner)
        helper.make_node("Einsum", ["S"], ["M"], equation="bcdd->dc"),
        # OUTv[d] = M[(d-1) mod 4]  (target ring colors)
        helper.make_node("Gather", ["M", "roll"], ["OUTv"], axis=0),
        # P[out,in] = sum_d OUTv[d,out] * M[d,in]  (permutation, summed over rings)
        helper.make_node("Einsum", ["OUTv", "M"], ["Psum"],
                         equation="do,di->oi"),
        # remove self-loops (degenerate inner pair for 6x6); >0 threshold handles it
        helper.make_node("Sub", ["Psum", "eye"], ["P"]),
        # output = permuted input channels (1x1 conv via einsum); graph output FREE
        helper.make_node("Einsum", ["P", "input"], ["output"],
                         equation="oi,bihw->bohw"),
    ]

    graph = helper.make_graph(
        nodes, "t298_ring_cycle",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
