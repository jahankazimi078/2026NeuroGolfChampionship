#!/usr/bin/env python3
"""Task 163 minimal rebuild: marker-directed 3x3 block move on an 11x11 grid.

Rule (verified 267/267 in numpy): the 11x11 input is a 3x3 array of 3x3 cells
separated by lines of color 5 (rows/cols 3 and 7). Exactly one interior cell
contains a marker of color 4 at local offset (lr, lc) inside its cell. The output
keeps the separators (color 5) in place, copies the marker's source-cell content
into the destination cell at grid position (lr, lc), and sets every other cell to
background (0).

So if the marker is at global (r, c): source cell = (r//4, c//4), destination
cell = (r%4, c%4), and out[lr*4+t, lc*4+t'] = in[cr*4+t, cc*4+t'] for t,t' in
{0,1,2}; separators preserved; everything else 0.

Graph (opset 12). Works on the active 11x11 region as a single color plane.
  in11   = Slice(input, 0:11, 0:11)               (1,10,11,11) f32
  cp     = Conv(in11, rngW=[0..9])                 (1,1,11,11)  f32  color plane
  cp2    = Reshape(cp -> (11,11))
  mk     = Slice(in11, ch 4)                       (1,1,11,11)  f32  marker plane
  mr     = ReduceSum(mk, axis W) -> (1,1,11) -> Reshape (1,11)  one-hot marker row
  mc     = ReduceSum(mk, axis H) -> (1,1,11) -> Reshape (1,11)  one-hot marker col
  R      = Reshape(MatMul(mr, RRflat(11,121)) -> (11,11))       row select matrix
  Craw   = Reshape(MatMul(mc, RRflat(11,121)) -> (11,11))
  Ct     = Transpose(Craw)
  m1     = MatMul(R, cp2)                          (11,11)
  moved  = MatMul(m1, Ct)                          (11,11)
  fin    = Add(moved, sep5)                        (11,11)  separators added
  finp   = Pad(fin, 0..30 with 200 sentinel)       (30,30)
  out    = Equal(Reshape(finp,(1,1,30,30)), rng)   (1,10,30,30) bool (FREE output)
Pad region = 200 so it matches no channel (decoded as "none" -> trimmed).
R and C are selection matrices gathered from a (11,11,11) constant by contracting
the one-hot marker row/col with MatMul (no argmax / Gather needed).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task163.onnx"
TASK = 163


def _rmat(r):
    cr, lr = r // 4, r % 4
    M = np.zeros((11, 11), np.float32)
    for t in range(3):
        M[lr * 4 + t, cr * 4 + t] = 1.0
    return M


def build():
    RR = np.zeros((11, 11, 11), np.float32)
    for r in range(11):
        if r % 4 != 3:
            RR[r] = _rmat(r)
    RRflat = RR.reshape(11, 121)

    sep5 = np.zeros((11, 11), np.float16)
    for x in (3, 7):
        sep5[x, :] = 5.0
        sep5[:, x] = 5.0
    RRflat = RRflat.astype(np.float16)

    rngW = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # conv weight
    rng = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)     # equal compare

    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "st0"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array([11, 11], np.int64), "e11"),
        numpy_helper.from_array(rngW, "rngW"),
        numpy_helper.from_array(np.array([11, 11], np.int64), "sh1111"),
        numpy_helper.from_array(np.array([1, 11], np.int64), "sh111"),
        numpy_helper.from_array(RRflat, "RRflat"),
        numpy_helper.from_array(sep5, "sep5"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 19, 19], np.int64), "pads"),
        numpy_helper.from_array(np.array(200, np.uint8), "sent"),
        numpy_helper.from_array(np.array([1, 1, 11, 11], np.int64), "sh11_4d"),
        numpy_helper.from_array(rng, "rng"),
    ]

    nodes = [
        # color plane via 1x1 conv contracting channels on full input -> (1,1,30,30)
        helper.make_node("Conv", ["input", "rngW"], ["cpfull"]),
        # crop active 11x11 region of color plane -> (1,1,11,11)
        helper.make_node("Slice", ["cpfull", "st0", "e11", "ax23"], ["cp4"]),
        helper.make_node("Cast", ["cp4"], ["cp4h"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["cp4h", "sh1111"], ["cp2"]),
        # marker plane = channel 4 cropped to 11x11 -> (1,1,11,11)
        helper.make_node("Slice", ["input", "mks", "mke", "mkax"], ["mk"]),
        helper.make_node("Cast", ["mk"], ["mkh"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", ["mkh"], ["mr3"], axes=[3], keepdims=0),
        helper.make_node("ReduceSum", ["mkh"], ["mc3"], axes=[2], keepdims=0),
        helper.make_node("Reshape", ["mr3", "sh111"], ["mr"]),
        helper.make_node("Reshape", ["mc3", "sh111"], ["mc"]),
        # selection matrices via one-hot contraction with the RR constant
        helper.make_node("MatMul", ["mr", "RRflat"], ["Rf"]),
        helper.make_node("MatMul", ["mc", "RRflat"], ["Cf"]),
        helper.make_node("Reshape", ["Rf", "sh1111"], ["R"]),
        helper.make_node("Reshape", ["Cf", "sh1111"], ["Craw"]),
        helper.make_node("Transpose", ["Craw"], ["Ct"], perm=[1, 0]),
        # block move
        helper.make_node("MatMul", ["R", "cp2"], ["m1"]),
        helper.make_node("MatMul", ["m1", "Ct"], ["moved"]),
        helper.make_node("Add", ["moved", "sep5"], ["fin"]),
        # output path in uint8 to keep intermediates small
        helper.make_node("Cast", ["fin"], ["finu"], to=TensorProto.UINT8),
        helper.make_node("Reshape", ["finu", "sh11_4d"], ["fin4"]),
        helper.make_node("Pad", ["fin4", "pads", "sent"], ["finp"]),
        helper.make_node("Equal", ["finp", "rng"], ["output"]),
    ]

    # consts for channel-4 + spatial marker slice
    init += [
        numpy_helper.from_array(np.array([4, 0, 0], np.int64), "mks"),
        numpy_helper.from_array(np.array([5, 11, 11], np.int64), "mke"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "mkax"),
    ]

    graph = helper.make_graph(
        nodes, "t163_marker_move",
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
