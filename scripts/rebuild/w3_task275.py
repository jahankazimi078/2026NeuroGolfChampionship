#!/usr/bin/env python3
"""Task 275 minimal rebuild: Kronecker(colors, shape-mask) (family=tile).

Rule (verified 266/266 in numpy + ORT):
  The input is n rows x 2n cols (horizontal) or 2n rows x n cols (vertical),
  n in {3,4}; it splits along its long axis into two n x n halves.  One half is
  a SHAPE MASK whose only nonzero color is 8; the other half is a COLORS grid
  (no 8s).  Which half is the mask varies per example.  The output is the
  Kronecker product:  out[r*n+a, c*n+b] = colors[r,c] * mask[a,b],  giving a
  (n*n) x (n*n) grid (9x9 for n=3, 16x16 for n=4).  Mask = (shape>0).

Construction (opset 12):
  g    = Conv1x1(input, [0..9])            -> value grid (1,1,30,30)
  g8   = Slice g to (1,1,8,8)              top-left 8x8 work region
  M8   = Equal(g8, 8)                      shape-mask plane (bool)
  C8   = g8 * (1-M8)                       colors plane (8s removed), fp16
  M8f  = Cast(M8 -> fp16)
  For each n in {3,4} (static slices on the 8x8 region):
    Cf = C8[:n,:n] + C8[:n,n:2n] + C8[n:2n,:n]   fold the two halves + both
    Mf = M8f[:n,:n] + M8f[:n,n:2n] + M8f[n:2n,:n] orientations onto top-left nxn
       (the colors half is nonzero only in its own slice, the unused
        orientation slice is all zero -> sums recover the nxn block)
    Cup = ConvTranspose(Cf, ones(n,n), stride n)  nearest-neighbour upscale x n
    Mt  = Tile(Mf, [1,1,n,n])                      tile the mask nxn
    V   = Cup * Mt                                  Kronecker value grid
    O   = Pad V to (1,1,16,16)                      (n=4 already 16x16)
  is4  = Greater(ReduceSum(input), 25)     in-grid cells = H*W = 18 (n=3) / 32
  V16  = Where(is4, O4, O3)                 (1,1,16,16) fp16
  lim  = Where(is4, 16, 9)                  grid side length
  inside = (rowidx<lim) & (colidx<lim)      (1,1,16,16) bool
  V16s = Where(inside, V16, -1)             sentinel -1 outside the output grid
  oneh = Equal(V16s, [0..9] as (1,10,1,1))  bool (1,10,16,16)  (ch0 fires on 0)
  out  = Pad(oneh, .. 14,14)                bool (1,10,30,30)  FREE output
Outside the n*n grid V16s=-1 matches no channel -> all <=0 (correct pad).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task275.onnx"
TASK = 275

F16 = TensorProto.FLOAT16


def _f16(arr, name):
    return numpy_helper.from_array(np.asarray(arr, np.float16), name)


def _i64(arr, name):
    return numpy_helper.from_array(np.asarray(arr, np.int64), name)


def build():
    init = [
        # 1x1 conv weight (out=1,in=10): channel c -> value c (fp32, on input)
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "w_idx"),
        # slice the work 8x8 region (all 10 channels)
        _i64([0, 0, 0, 0], "s0"),
        _i64([1, 10, 8, 8], "s8c"),
        _i64([0, 1, 2, 3], "ax4"),
        # upscale kernels (ones), shape (1,1,n,n)
        _f16(np.ones((1, 1, 3, 3), np.float16), "ones3"),
        _f16(np.ones((1, 1, 4, 4), np.float16), "ones4"),
        # tile repeats
        _i64([1, 1, 3, 3], "rep3"),
        _i64([1, 1, 4, 4], "rep4"),
        # pad V3 (9x9) -> 16x16 (top-left)
        _i64([0, 0, 0, 0, 0, 0, 7, 7], "pad9to16"),
        # constants
        _f16(8.0, "c8"),
        _f16(1.0, "c1"),
        numpy_helper.from_array(np.asarray(25.0, np.float32), "c25"),
        _f16(-1.0, "neg1"),
        _f16(16.0, "lim16"),
        _f16(9.0, "lim9"),
        # one-hot range (1,10,1,1) = [0..9]
        _f16(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "rng"),
        # row / col index ramps (1,1,16,1) and (1,1,1,16)
        _f16(np.arange(16, dtype=np.float16).reshape(1, 1, 16, 1), "rowidx"),
        _f16(np.arange(16, dtype=np.float16).reshape(1, 1, 1, 16), "colidx"),
        # final pad value grid (1,1,16,16) -> (1,1,30,30) with sentinel -1
        _i64([0, 0, 0, 0, 0, 0, 14, 14], "pad16to30"),
    ]

    def slc(name_in, name_out, lo, hi):
        # static slice on axes 2,3 of a (1,1,H,W) tensor
        st = _i64([0, 0, lo[0], lo[1]], name_out + "_st")
        en = _i64([1, 1, hi[0], hi[1]], name_out + "_en")
        init.append(st)
        init.append(en)
        return helper.make_node("Slice", [name_in, name_out + "_st",
                                           name_out + "_en", "ax4"], [name_out])

    nodes = [
        helper.make_node("Slice", ["input", "s0", "s8c", "ax4"], ["in8"]),
        helper.make_node("Conv", ["in8", "w_idx"], ["g32"],
                         kernel_shape=[1, 1]),
        helper.make_node("Cast", ["g32"], ["g8"], to=F16),
        helper.make_node("Equal", ["g8", "c8"], ["M8b"]),
        helper.make_node("Cast", ["M8b"], ["M8f"], to=F16),
        helper.make_node("Sub", ["c1", "M8f"], ["notM8"]),
        helper.make_node("Mul", ["g8", "notM8"], ["C8"]),
    ]

    # fold helper for a given n
    def fold(src, n, tag):
        # three slices: [:n,:n], [:n,n:2n], [n:2n,:n]
        nodes.append(slc(src, f"{tag}_a", (0, 0), (n, n)))
        nodes.append(slc(src, f"{tag}_b", (0, n), (n, 2 * n)))
        nodes.append(slc(src, f"{tag}_c", (n, 0), (2 * n, n)))
        nodes.append(helper.make_node(
            "Add", [f"{tag}_a", f"{tag}_b"], [f"{tag}_ab"]))
        nodes.append(helper.make_node(
            "Add", [f"{tag}_ab", f"{tag}_c"], [f"{tag}"]))

    for n in (3, 4):
        fold("C8", n, f"Cf{n}")
        fold("M8f", n, f"Mf{n}")
        nodes.append(helper.make_node(
            "ConvTranspose", [f"Cf{n}", f"ones{n}"], [f"Cup{n}"],
            kernel_shape=[n, n], strides=[n, n]))
        nodes.append(helper.make_node(
            "Tile", [f"Mf{n}", f"rep{n}"], [f"Mt{n}"]))
        nodes.append(helper.make_node(
            "Mul", [f"Cup{n}", f"Mt{n}"], [f"V{n}"]))

    # V4 is already (1,1,16,16); pad V3 (9x9) to 16x16
    nodes.append(helper.make_node("Pad", ["V3", "pad9to16"], ["O3"]))

    nodes += [
        helper.make_node("ReduceSum", ["input"], ["tot"], keepdims=0),
        helper.make_node("Greater", ["tot", "c25"], ["is4"]),
        helper.make_node("Where", ["is4", "V4", "O3"], ["V16"]),
        helper.make_node("Where", ["is4", "lim16", "lim9"], ["lim"]),
        helper.make_node("Less", ["rowidx", "lim"], ["rin"]),
        helper.make_node("Less", ["colidx", "lim"], ["cin"]),
        helper.make_node("And", ["rin", "cin"], ["inside"]),
        helper.make_node("Where", ["inside", "V16", "neg1"], ["V16s"]),
        helper.make_node("Pad", ["V16s", "pad16to30", "neg1"], ["V30"]),
        helper.make_node("Equal", ["V30", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t275_kron",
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


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK}.json"))
    allex = task["train"] + task["test"] + task["arc-gen"]
    bad = 0
    for e in allex:
        i = np.array(e["input"]); o = np.array(e["output"])
        H, W = i.shape; n = min(H, W)
        C = np.where(i == 8, 0, i)
        M = (i == 8).astype(int)
        C8 = np.zeros((8, 8), int); C8[:H, :W] = C
        M8 = np.zeros((8, 8), int); M8[:H, :W] = M
        Cf = C8[:n, :n] + C8[:n, n:2 * n] + C8[n:2 * n, :n]
        Mf = M8[:n, :n] + M8[:n, n:2 * n] + M8[n:2 * n, :n]
        Mf = (Mf > 0).astype(int)
        out = np.kron(Cf, Mf)
        if not (out.shape == o.shape and np.array_equal(out, o)):
            bad += 1
    print(f"numpy rule: {len(allex) - bad}/{len(allex)} exact")
    return bad


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    verify_numpy()
    build()
    verify()
