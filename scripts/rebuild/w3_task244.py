#!/usr/bin/env python
"""task244 minimal ONNX rebuild (beats current cost 31770, 14.63 pts).

Rule (verified 266/266 on train+test+arc-gen):
  Input is an N x N grid of uniform-color cells (N in {3,4}, cell size 2..6,
  content-dependent) separated by single uniform separator rows/cols of a
  per-grid separator color (any 1..9).  Each cell is one solid color (0 or a
  content color; several content colors may coexist).  Output is the N x N map
  of cell colors, MIRRORED LEFT-RIGHT: out[i,j] = cellcolor[i, N-1-j].

General structure (no hard-coded sizes/colors/positions):
  * A separator line is a *uniform real* line -> one channel covers the whole
    line width W: detect via ReduceMax_c(sum_x X) == sum_{c,x} X  (both = W).
  * A block-top = real & not-separator & previous-line-is-separator.  The k-th
    block-top is output line k.  Columns are ranked from the RIGHT (mirror); this
    handles N=3 and N=4 uniformly.
  * Selection matrices S_row, S_col (K=4 x 30) are one-hot at block-top positions
    (CumSum-rank + Equal(rank, 0..3), masked by top).
  * Color plane = 1x1 Conv(X, [0..9]) -> (1,1,30,30) integer colors.  Pool it by
    two MatMuls: T = S_row @ cplane (1,1,K,30); P = T @ S_col^T (1,1,K,K), the
    mirrored color map.  Expand to one-hot via Equal(P, channel-ids) -> (1,10,K,K)
    and MULTIPLY by a present mask (outer product of which block-rows / -cols
    exist) so that for N<K the missing cells fire NO channel (pad must be <=0).
    Pad to (1,10,30,30).

Output semantics: a real cell of color 0 keeps channel-0 = 1 (>0); pad/absent
cells fire no channel (<=0).  Exactly one channel >0 per in-grid cell (verified).
Output tensor is FREE (Pad target == graph output): cost = intermediate mem + params.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task244.onnx"
TASK = 244
K = 4  # KMAX: max grid dim N


def build():
    convW = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # color weights
    init = [
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(convW, "convW"),                   # color plane
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "chids"),
        # shift sep by 1 (Slice 0:29 axis1, Pad leading 1)
        numpy_helper.from_array(np.array([0], np.int64), "s0"),
        numpy_helper.from_array(np.array([29], np.int64), "s29"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array([0, 1, 0, 0], np.int64), "padfront"),
        # final pad (1,10,K,K) -> (1,10,30,30)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64), "padout"),
    ]

    def top_block(p, pres_axes, line_axis):
        # uniform-real line via the color plane: max_x(cplane)*present == sum_x(cplane)
        nm = lambda s: f"{p}_{s}"
        return [
            helper.make_node("ReduceSum", ["input"], [nm("pres")],
                             axes=pres_axes, keepdims=0),          # (1,30) real count
            helper.make_node("ReduceMax", ["cplane"], [nm("cmx")],
                             axes=[line_axis], keepdims=0),        # (1,1,30)
            helper.make_node("ReduceSum", ["cplane"], [nm("csum")],
                             axes=[line_axis], keepdims=0),        # (1,1,30)
            helper.make_node("Reshape", [nm("cmx"), "sh130"], [nm("cmax")]),  # (1,30)
            helper.make_node("Reshape", [nm("csum"), "sh130"], [nm("cs2")]),  # (1,30)
            helper.make_node("Mul", [nm("cmax"), nm("pres")], [nm("mp")]),    # (1,30)
            helper.make_node("Equal", [nm("mp"), nm("cs2")], [nm("uni")]),
            helper.make_node("Greater", [nm("pres"), "half"], [nm("real")]),
            helper.make_node("And", [nm("uni"), nm("real")], [nm("sepb")]),
            helper.make_node("Cast", [nm("sepb")], [nm("sep")],
                             to=TensorProto.FLOAT),
            helper.make_node("Cast", [nm("real")], [nm("realf")],
                             to=TensorProto.FLOAT),
            helper.make_node("Slice", [nm("sep"), "s0", "s29", "ax1"],
                             [nm("sepsl")]),
            helper.make_node("Pad", [nm("sepsl"), "padfront", "one"],
                             [nm("prev")], mode="constant"),
            helper.make_node("Sub", ["one", nm("sep")], [nm("nsep")]),
            helper.make_node("Mul", [nm("realf"), nm("nsep")], [nm("t1")]),
            helper.make_node("Mul", [nm("t1"), nm("prev")], [nm("top")]),
        ], nm("top")

    # color plane up front (used by both detection and pooling)
    conv = [helper.make_node("Conv", ["input", "convW"], ["cplane"],
                             kernel_shape=[1, 1])]              # (1,1,30,30)
    rnodes, rtop = top_block("r", [1, 3], 3)  # rows: reduce within-row (axis3)
    cnodes, ctop = top_block("c", [1, 2], 2)  # cols: reduce within-col (axis2)

    def sel(p, top, topb, mirror, kar_name, sh4):
        """Build the 4D matmul-ready selection tensor and the present (K,) vector.
        sh4 reshapes the (1,30) idx so that Equal(kar4, idx4) yields the wanted
        4D shape directly: rows -> (1,1,K,30); cols -> (1,1,30,K)."""
        nm = lambda s: f"{p}_{s}"
        nodes = [
            helper.make_node("CumSum", [top, "ax1"], [nm("cs")]),
            helper.make_node("Sub", [nm("cs"), "one"], [nm("idx0")]),  # (1,30) rank
            helper.make_node("ReduceSum", [top], [nm("ntop")],
                             axes=[1], keepdims=1),                     # (1,1) count
        ]
        if mirror:
            nodes += [
                helper.make_node("Sub", [nm("ntop"), "one"], [nm("nm1")]),
                helper.make_node("Sub", [nm("nm1"), nm("idx0")], [nm("idxm")]),
            ]
            idxsrc = nm("idxm")
        else:
            idxsrc = nm("idx0")
        nodes += [
            # mask rank by top (else huge garbage rank won't equal any kar anyway,
            # but cells where top==0 carry the previous cumsum value -> must mask)
            helper.make_node("Where", [topb, idxsrc, "negk"], [nm("idxw")]),
            helper.make_node("Reshape", [nm("idxw"), sh4], [nm("idx4")]),
            helper.make_node("Equal", [kar_name, nm("idx4")], [nm("S")]),  # 4D bool
            # present (K,): rank < ntop  (karK < ntop)
            helper.make_node("Less", ["karK", nm("ntop")], [nm("presb")]),
        ]
        return nodes, nm("S"), nm("presb")

    # bool versions of top for Where masking
    topbool = [
        helper.make_node("Greater", [rtop, "half"], ["r_topb"]),
        helper.make_node("Greater", [ctop, "half"], ["c_topb"]),
    ]
    snodes_r, Sr4, rpres = sel("sr", rtop, "r_topb", False, "karR", "sh4r")
    snodes_c, Sc4, cpres = sel("sc", ctop, "c_topb", True, "karC", "sh4c")

    pool = [
        helper.make_node("Cast", [Sr4], ["Sr4f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", [Sc4], ["Sc4f"], to=TensorProto.FLOAT),
        helper.make_node("MatMul", ["Sr4f", "cplane"], ["T"]),    # (1,1,K,30)
        helper.make_node("MatMul", ["T", "Sc4f"], ["P"]),         # (1,1,K,K) colors
        helper.make_node("Equal", ["P", "chids"], ["ohb"]),       # (1,10,K,K) bool
        # present mask outer product: rpres (K,) -> (1,1,K,1); cpres (K,)->(1,1,1,K)
        helper.make_node("Reshape", [rpres, "shRp"], ["rowgc"]),
        helper.make_node("Reshape", [cpres, "shCp"], ["colgc"]),
        helper.make_node("And", ["rowgc", "colgc"], ["pres"]),     # (1,1,K,K) bool
        helper.make_node("And", ["ohb", "pres"], ["ohm"]),         # (1,10,K,K) bool
        helper.make_node("Cast", ["ohm"], ["ohmu"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["ohmu", "padout"], ["output"], mode="constant"),
    ]
    snodes_r = topbool[:1] + snodes_r
    snodes_c = topbool[1:] + snodes_c

    init += [
        # kar reshaped per orientation for direct 4D Equal
        numpy_helper.from_array(
            np.arange(K, dtype=np.float32).reshape(1, 1, K, 1), "karR"),
        numpy_helper.from_array(
            np.arange(K, dtype=np.float32).reshape(1, 1, 1, K), "karC"),
        numpy_helper.from_array(
            np.arange(K, dtype=np.float32).reshape(1, K), "karK"),  # for Less present
        numpy_helper.from_array(np.array([1, 1, 1, 30], np.int64), "sh4r"),
        numpy_helper.from_array(np.array([1, 1, 30, 1], np.int64), "sh4c"),
        numpy_helper.from_array(np.array(-1.0, np.float32), "negk"),
        numpy_helper.from_array(np.array([1, 1, K, 1], np.int64), "shRp"),
        numpy_helper.from_array(np.array([1, 1, 1, K], np.int64), "shCp"),
        numpy_helper.from_array(np.array([1, 30], np.int64), "sh130"),
    ]

    nodes = conv + rnodes + cnodes + snodes_r + snodes_c + pool
    graph = helper.make_graph(
        nodes, "t244_cellmap_mirror",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points if points is not None else None}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
