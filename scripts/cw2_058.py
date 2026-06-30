"""cw2 task058: input is always all-zero NxN; output is a deterministic square spiral (color 3) in N.
Conv-free, opset-13, uint8/bool small-grid intermediates. Single float 30x30 is the in-grid mask.

Spiral rule (verified 0-wrong on all 22 examples):
  d = min(R, C, n-1-R, n-1-C); ev = (d even)
  arm: le=(2C<=n-2); cancel=(2C==n-2 & C even); excB=le & ~cancel; arm=C+1 where excB;
       exc = (R == arm)
  val = ev XOR exc;  cell = 3 where (val & in-grid) else 0.
"""
import os, numpy as np, onnx
from onnx import helper, TensorProto as TP

H = W = 30
OUT_DIR = (str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/processed/campaign_w2_H/models')


def build():
    nodes, inits = [], []

    def C(name, arr, dtype):
        inits.append(helper.make_tensor(name, dtype, list(arr.shape), arr.flatten().tolist()))

    # --- in-grid mask from input (channel-sum). single float 30x30. ---
    nodes.append(helper.make_node("ReduceMax", ["input"], ["Pf"], axes=[1], keepdims=1, name="Pf"))  # (1,1,30,30) f32, 1 in grid
    C("half", np.array(0.5, np.float32), TP.FLOAT)
    nodes.append(helper.make_node("Greater", ["Pf", "half"], ["ingrid"], name="ingrid"))  # bool (1,1,30,30)

    # --- derive N (uint8) ---
    # colcount = ReduceSum(Pf) over rows (axis2) -> (1,1,1,30); N = ReduceMax over cols. Pf is 1 in grid.
    C("ax2", np.array([2], np.int64), TP.INT64)
    nodes.append(helper.make_node("ReduceSum", ["Pf", "ax2"], ["colcount"], keepdims=1, name="colcount"))  # (1,1,1,30) f32
    nodes.append(helper.make_node("ReduceMax", ["colcount"], ["nf"], axes=[3], keepdims=1, name="nf"))  # (1,1,1,1) f32 = N

    # cast N to float16 for cheap arithmetic
    nodes.append(helper.make_node("Cast", ["nf"], ["nfh"], to=TP.FLOAT16, name="nfh"))  # (1,1,1,1) f16

    # --- R, C index grids (float16; small broadcast operands) ---
    R = np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1)
    Cc = np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30)
    C("Rg", R, TP.FLOAT16)
    C("Cg", Cc, TP.FLOAT16)

    C("one", np.array(1.0, np.float16), TP.FLOAT16)
    C("two", np.array(2.0, np.float16), TP.FLOAT16)
    nodes.append(helper.make_node("Sub", ["nfh", "one"], ["nm1"], name="nm1"))  # N-1 (1,1,1,1)
    nodes.append(helper.make_node("Sub", ["nm1", "Rg"], ["nm1R"], name="nm1R"))  # (1,1,30,1) f16
    nodes.append(helper.make_node("Sub", ["nm1", "Cg"], ["nm1C"], name="nm1C"))  # (1,1,1,30) f16
    # cast the 4 small operands to uint8, Min in uint8 -> d uint8 (900B). (outside-grid wrap is harmless;
    # d is only consumed where ingrid is true.)
    nodes.append(helper.make_node("Cast", ["Rg"], ["Ru"], to=TP.UINT8, name="Ru"))
    nodes.append(helper.make_node("Cast", ["Cg"], ["CuD"], to=TP.UINT8, name="CuD"))
    nodes.append(helper.make_node("Cast", ["nm1R"], ["nm1Ru"], to=TP.UINT8, name="nm1Ru"))
    nodes.append(helper.make_node("Cast", ["nm1C"], ["nm1Cu"], to=TP.UINT8, name="nm1Cu"))
    nodes.append(helper.make_node("Min", ["Ru", "CuD", "nm1Ru", "nm1Cu"], ["du"], name="du"))  # uint8 (1,1,30,30)
    C("two_u", np.array(2, np.uint8), TP.UINT8)
    C("zero_u", np.array(0, np.uint8), TP.UINT8)
    nodes.append(helper.make_node("Mod", ["du", "two_u"], ["dmod"], name="dmod"))  # uint8 (Mod supports uint8)
    nodes.append(helper.make_node("Equal", ["dmod", "zero_u"], ["ev"], name="ev"))  # bool (1,1,30,30)

    # arm exception (small 1x30 tensors in f16)
    nodes.append(helper.make_node("Sub", ["nfh", "two"], ["nm2"], name="nm2"))  # N-2 (1,1,1,1)
    nodes.append(helper.make_node("Mul", ["Cg", "two"], ["c2"], name="c2"))  # 2C (1,1,1,30)
    nodes.append(helper.make_node("LessOrEqual", ["c2", "nm2"], ["le"], name="le"))  # (1,1,1,30) bool
    nodes.append(helper.make_node("Equal", ["c2", "nm2"], ["eqb"], name="eqb"))  # bool
    nodes.append(helper.make_node("Cast", ["Cg"], ["Cu"], to=TP.UINT8, name="Cu"))  # (1,1,1,30) uint8
    nodes.append(helper.make_node("Mod", ["Cu", "two_u"], ["cmod"], name="cmod"))
    nodes.append(helper.make_node("Equal", ["cmod", "zero_u"], ["ceven"], name="ceven"))
    nodes.append(helper.make_node("And", ["eqb", "ceven"], ["cancel"], name="cancel"))
    nodes.append(helper.make_node("Not", ["cancel"], ["keep"], name="keep"))
    nodes.append(helper.make_node("And", ["le", "keep"], ["excB"], name="excB"))  # (1,1,1,30) bool
    nodes.append(helper.make_node("Add", ["Cg", "one"], ["cp1"], name="cp1"))  # C+1 (1,1,1,30)
    C("sentf", np.array(-999.0, np.float16), TP.FLOAT16)
    nodes.append(helper.make_node("Where", ["excB", "cp1", "sentf"], ["arm"], name="arm"))  # (1,1,1,30) f16
    nodes.append(helper.make_node("Equal", ["Rg", "arm"], ["exc"], name="exc"))  # (1,1,30,30) bool

    nodes.append(helper.make_node("Xor", ["ev", "exc"], ["val"], name="val"))  # (1,1,30,30) bool
    nodes.append(helper.make_node("And", ["val", "ingrid"], ["S"], name="S"))  # bool

    # --- assemble color grid in code-space: code = color+1 (so padding 0 -> no channel). ---
    # in-grid background -> code 1 ; spiral cell -> code 4 (color3+1) ; outside grid -> 0.
    C("c4", np.array(4, np.uint8), TP.UINT8)   # color3 -> code4
    C("c1", np.array(1, np.uint8), TP.UINT8)   # color0 (bg) -> code1
    C("c0", np.array(0, np.uint8), TP.UINT8)   # outside -> code0
    nodes.append(helper.make_node("Where", ["ingrid", "c1", "c0"], ["bgcode"], name="bgcode"))  # bg/padding
    nodes.append(helper.make_node("Where", ["S", "c4", "bgcode"], ["idx"], name="idx"))  # (1,1,30,30) uint8

    # final one-hot output: channel c set where idx == c+1
    C("rng", np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1), TP.UINT8)
    nodes.append(helper.make_node("Equal", ["idx", "rng"], ["output"], name="output"))

    graph = helper.make_graph(
        nodes, "cw2_058",
        [helper.make_tensor_value_info("input", TP.FLOAT, [1, 10, H, W])],
        [helper.make_tensor_value_info("output", TP.BOOL, [1, 10, H, W])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    m.ir_version = 7
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "task058.onnx")
    onnx.save(m, path)
    return path


if __name__ == "__main__":
    print("wrote", build())
