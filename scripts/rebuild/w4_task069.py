#!/usr/bin/env python3
"""Task 069 minimal rebuild: recolor each 8-shape by the key palette (positional).

Rule (verified 264/264 in numpy on train+test+arc-gen):
  The grid contains exactly one colored shape made of non-8 colors (the KEY) plus
  three shapes made of color 8, each a translate (congruent copy) of the key. The
  output erases the key and recolors every 8-shape by stamping the key's per-cell
  colors aligned by bounding-box top-left corner. For each 8-cell (y,x) whose
  component bbox top-left is (minY,minX), output color =
  keycolor[keyTLy + (y-minY), keyTLx + (x-minX)]; non-8 cells -> 0.

  minY/minX (per-component bbox top-left, broadcast to every cell of its component)
  are computed by 3 rounds of 8-neighbour MIN propagation over the 8-mask, seeded
  with each cell's own y / x coordinate (BIG sentinel elsewhere), re-masking non-8
  cells back to BIG each round so values never cross components. 3 rounds suffice
  (max bbox 3x4 -> Chebyshev diameter <= 3). 8-connectivity does not merge shapes
  here (verified). MIN over the 3x3 window is done as -MaxPool(-P).

Graph (opset 12): coordinates packed (1,2,30,30) fp16; per round = Neg, MaxPool 3x3,
Neg, Where re-mask. Then linear source index -> Gather from flattened keycolor (900,)
-> Equal vs [0..9] (free bool output). Small fp16 / uint8 intermediates only.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task069.onnx"
TASK = 69
H = W = 30
BIG = 100.0
ROUNDS = 3
F16 = TensorProto.FLOAT16


def f16(x):
    return np.array(x, np.float16)


def build():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float16)
    coordYX = np.stack([yy, xx])[None].astype(np.float16)  # (1,2,30,30)

    init = [
        # 1x1 conv weights (fp16): keycolor grid, eight mask, present
        numpy_helper.from_array(
            np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 9], np.float32).reshape(1, 10, 1, 1), "wcolor"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0], np.float32).reshape(1, 10, 1, 1), "w8"),
        numpy_helper.from_array(np.ones((1, 10, 1, 1), np.float32), "wpres"),
        numpy_helper.from_array(f16(BIG), "big"),
        numpy_helper.from_array(f16(-BIG), "negbig"),
        numpy_helper.from_array(f16(0.0), "zero"),
        numpy_helper.from_array(f16(0.5), "half"),
        numpy_helper.from_array(f16(H - 1), "hm1"),
        numpy_helper.from_array(f16(W), "wf"),
        numpy_helper.from_array(f16(250.0), "two50"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half32"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero32"),
        numpy_helper.from_array(np.array(250.0, np.float32), "two50_32"),
        numpy_helper.from_array(coordYX, "coordYX"),
        # complement coords for uint8 MIN-via-MAXPOOL propagation: comp = 100 - coord
        numpy_helper.from_array(
            (100 - coordYX.astype(np.int64)).astype(np.uint8), "compYX"),
        numpy_helper.from_array(np.array(0, np.uint8), "u8zero"),
        numpy_helper.from_array(f16(-100.0), "neg100"),
        numpy_helper.from_array(np.array([900], np.int64), "shape900"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng10"),
        # slice helpers
        numpy_helper.from_array(np.array([0], np.int64), "s0"),
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([2], np.int64), "s2"),
        numpy_helper.from_array(np.array([1], np.int64), "axch"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "w8"], ["eightf"]),       # (1,1,30,30) fp32
        helper.make_node("Conv", ["input", "wpres"], ["present"]),
        helper.make_node("Conv", ["input", "wcolor"], ["keycolorg"]),
        helper.make_node("Greater", ["eightf", "half32"], ["emask"]),  # bool eight
        # uint8 complement space: P = where(eight, 100-coord, 0); min(coord) == 100 - max(comp)
        helper.make_node("Where", ["emask", "compYX", "u8zero"], ["P0"]),  # (1,2,30,30) uint8
    ]

    cur = "P0"
    for r in range(ROUNDS):
        nodes.append(helper.make_node("MaxPool", [cur], [f"mp{r}"],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Where", ["emask", f"mp{r}", "u8zero"], [f"P{r + 1}"]))
        cur = f"P{r + 1}"

    # cur holds [100-minY, 100-minX] over eight cells; split + cast to fp16
    nodes.append(helper.make_node("Slice", [cur, "s0", "s1", "axch"], ["compYu"]))
    nodes.append(helper.make_node("Slice", [cur, "s1", "s2", "axch"], ["compXu"]))
    nodes.append(helper.make_node("Cast", ["compYu"], ["compY"], to=F16))
    nodes.append(helper.make_node("Cast", ["compXu"], ["compX"], to=F16))
    nodes.append(helper.make_node("Slice", ["coordYX", "s0", "s1", "axch"], ["ygrid"]))
    nodes.append(helper.make_node("Slice", ["coordYX", "s1", "s2", "axch"], ["xgrid"]))

    # key top-left coords
    nodes.append(helper.make_node("Greater", ["keycolorg", "half32"], ["kmask"]))
    nodes.append(helper.make_node("Where", ["kmask", "ygrid", "big"], ["ykey"]))
    nodes.append(helper.make_node("Where", ["kmask", "xgrid", "big"], ["xkey"]))
    nodes.append(helper.make_node("ReduceMin", ["ykey"], ["kY"], keepdims=1))
    nodes.append(helper.make_node("ReduceMin", ["xkey"], ["kX"], keepdims=1))

    # source = key_tl + (cell - comp_tl); minY = 100 - compY, so
    # srcYr = ygrid + kY - minY = ygrid + kY + compY - 100
    nodes.append(helper.make_node("Sum", ["ygrid", "kY", "compY", "neg100"], ["srcYr"]))
    nodes.append(helper.make_node("Sum", ["xgrid", "kX", "compX", "neg100"], ["srcXr"]))
    nodes.append(helper.make_node("Clip", ["srcYr", "zero", "hm1"], ["srcY"]))
    nodes.append(helper.make_node("Clip", ["srcXr", "zero", "hm1"], ["srcX"]))
    nodes.append(helper.make_node("Mul", ["srcY", "wf"], ["srcYw"]))
    nodes.append(helper.make_node("Add", ["srcYw", "srcX"], ["lin_f"]))
    nodes.append(helper.make_node("Cast", ["lin_f"], ["lin_i"], to=TensorProto.INT32))
    nodes.append(helper.make_node("Cast", ["keycolorg"], ["kch"], to=F16))
    nodes.append(helper.make_node("Reshape", ["kch", "shape900"], ["kcflat"]))
    nodes.append(helper.make_node("Gather", ["kcflat", "lin_i"], ["gath"], axis=0))  # (1,1,30,30)
    # mask: 8 cells -> recolor; inside-grid non-8 -> 0(bg); outside grid -> 250 sentinel
    nodes.append(helper.make_node("Where", ["emask", "gath", "zero"], ["Minside"]))
    nodes.append(helper.make_node("Greater", ["present", "half32"], ["pres"]))
    nodes.append(helper.make_node("Where", ["pres", "Minside", "two50"], ["Mcol_f"]))
    nodes.append(helper.make_node("Cast", ["Mcol_f"], ["Mcol"], to=TensorProto.UINT8))
    nodes.append(helper.make_node("Equal", ["Mcol", "rng10"], ["output"]))

    graph = helper.make_graph(
        nodes, "t069_recolor_by_key",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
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
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
