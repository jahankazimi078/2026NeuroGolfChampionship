#!/usr/bin/env python3
"""Task 325 minimal rebuild: count connected components -> N x N identity (color 8).

Rule (verified 266/266 in numpy): the input holds N 8-connected objects (color 8
on color-0 background). Output is the N x N identity matrix in color 8. N in 1..6.

We count components via the Euler characteristic.  Objects may contain a single
isolated background hole (a 0 whose 4 orthogonal neighbours are all 8); that
would corrupt the count, so we first fill such single-cell holes.  After filling
there are no holes, so for the filled foreground f:

    N = V - Eh - Ev + F
      V  = #foreground cells
      Eh = #horizontally-adjacent foreground pairs
      Ev = #vertically-adjacent foreground pairs
      F  = #full 2x2 foreground blocks

(Euler characteristic; equals the 8-connected component count once holes are
filled -- the summed 2x2 multilinear form of the 8-connectivity Euler number is
exactly V-E4+F.)  All terms are shifted ANDs of f, reduced to scalars.

Output: row mask m[k]=(k<N); block=m[:,None]&m[None,:] (top-left N x N region);
diagonal-lit = block & I30.  uint8 code grid M = 8 on the lit diagonal, 0 in-grid
off-diagonal, 201 (sentinel) outside; output = Equal(M,[0..9]) so channel 0
fires in-grid background, channel 8 on the diagonal, outside matches nothing
(decoded as color 10 -> cropped).  Output tensor is FREE.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task325.onnx"
TASK = 325


def build():
    init = [
        numpy_helper.from_array(np.array([8], np.int64), "c8"),
        numpy_helper.from_array(np.array([9], np.int64), "c9"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zerof"),
        # plus-kernel orthogonal-neighbour-sum conv (1,1,3,3) with pads -> (1,1,30,30)
        numpy_helper.from_array(
            np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float16)
            .reshape(1, 1, 3, 3), "plus"),
        numpy_helper.from_array(np.array(4.0, np.float16), "four"),
        # slice bounds for shifted overlaps
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([-1], np.int64), "im1"),
        numpy_helper.from_array(np.array([99], np.int64), "i99"),
        numpy_helper.from_array(np.array([2], np.int64), "ax2"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        # output construction
        numpy_helper.from_array(np.arange(30, dtype=np.float16), "rng30"),
        numpy_helper.from_array(np.array([30, 1], np.int64), "shp_col"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "shp_row"),
        numpy_helper.from_array(np.eye(30, dtype=bool), "ident"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(8, np.uint8), "u8"),
        numpy_helper.from_array(np.array(201, np.uint8), "sent"),
        numpy_helper.from_array(np.array([1, 1, 30, 30], np.int64), "shp4"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "palette"),
    ]

    nodes = [
        # foreground (channel 8) as fp16 (1,1,30,30), then bool
        helper.make_node("Slice", ["input", "c8", "c9", "ax1"], ["fgsl"]),
        helper.make_node("Cast", ["fgsl"], ["fgh"], to=TensorProto.FLOAT16),
        helper.make_node("Greater", ["fgh", "zerof"], ["fgb"]),
        # single-cell hole fill: cell with 4 orthogonal fg neighbours
        helper.make_node("Conv", ["fgh", "plus"], ["nsum"], pads=[1, 1, 1, 1]),
        helper.make_node("Equal", ["nsum", "four"], ["hole"]),  # bool (1,1,30,30)
        helper.make_node("Or", ["fgb", "hole"], ["f"]),         # filled bool
        helper.make_node("Cast", ["f"], ["fu"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", ["fu"], ["V"], keepdims=0),
        # horizontal edges over (30,29) overlap: f[:,:,:,:-1] & f[:,:,:,1:]
        helper.make_node("Slice", ["f", "i0", "im1", "ax3"], ["fL"]),
        helper.make_node("Slice", ["f", "i1", "i99", "ax3"], ["fR"]),
        helper.make_node("And", ["fL", "fR"], ["eh"]),          # (1,1,30,29)
        helper.make_node("Cast", ["eh"], ["ehu"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", ["ehu"], ["Eh"], keepdims=0),
        # vertical edges over (29,30): f[:,:,:-1,:] & f[:,:,1:,:]
        helper.make_node("Slice", ["f", "i0", "im1", "ax2"], ["fU"]),
        helper.make_node("Slice", ["f", "i1", "i99", "ax2"], ["fD"]),
        helper.make_node("And", ["fU", "fD"], ["ev"]),
        helper.make_node("Cast", ["ev"], ["evu"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", ["evu"], ["Ev"], keepdims=0),
        # faces over (29,29): eh[:,:,:-1,:] & eh[:,:,1:,:]
        helper.make_node("Slice", ["eh", "i0", "im1", "ax2"], ["ehU"]),
        helper.make_node("Slice", ["eh", "i1", "i99", "ax2"], ["ehD"]),
        helper.make_node("And", ["ehU", "ehD"], ["face"]),
        helper.make_node("Cast", ["face"], ["faceu"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", ["faceu"], ["F"], keepdims=0),
        # N = V - Eh - Ev + F
        helper.make_node("Sub", ["V", "Eh"], ["t1"]),
        helper.make_node("Sub", ["t1", "Ev"], ["t2"]),
        helper.make_node("Add", ["t2", "F"], ["N"]),
        # output construction
        helper.make_node("Less", ["rng30", "N"], ["m"]),
        helper.make_node("Reshape", ["m", "shp_col"], ["mc"]),
        helper.make_node("Reshape", ["m", "shp_row"], ["mr"]),
        helper.make_node("And", ["mc", "mr"], ["block"]),
        helper.make_node("And", ["block", "ident"], ["dlit"]),
        helper.make_node("Where", ["block", "u0", "sent"], ["inner"]),
        helper.make_node("Where", ["dlit", "u8", "inner"], ["M"]),
        helper.make_node("Reshape", ["M", "shp4"], ["M4"]),
        helper.make_node("Equal", ["M4", "palette"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t325_cc_identity",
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
