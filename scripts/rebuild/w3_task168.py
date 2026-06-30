#!/usr/bin/env python3
"""Task 168 minimal rebuild: L-tromino missing-corner diagonal rays.

Rule (verified 265/265 in numpy + ORT): grids are 10x10 with exactly one nonzero
color.  Every object is an L-tromino (3 cells of some 2x2 block).  The block's
missing corner emits a diagonal ray of the object's color, in the direction
pointing from the object's centre through the missing corner, starting one cell
*beyond* the missing corner and running to the grid edge.  Original cells stay.

Equivalent local form used here:  for each of the 4 diagonal directions
(sr,sc) in {-1,1}^2, a cell C is a "missing corner" of that direction iff C is
empty and its 3 neighbours at (-sr,0),(0,-sc),(-sr,-sc) are all present.  A cell
(rr,cc) is a ray cell for direction (sr,sc) iff a missing corner of that
direction sits at (rr-k*sr, cc-k*sc) for some k>=1.

Graph (opset 12, ~9 nodes):
  M    = ReduceSum(input, axis=1)              (1,1,30,30) f32  present mask
  Ms   = Slice M -> 10x10, Cast f16            (1,1,10,10) f16
  det  = Conv(Ms, Kdet(4,1,3,3), pad=1)        (1,4,10,10) f16
         per dir d: centre weight -9, the 3 L-neighbours +1.  >2.5 iff
         empty centre with the 3 neighbours present (missing corner of dir d).
  detb = Greater(det,2.5) -> Cast f16          (1,4,10,10) f16
  ray4 = Conv(detb, Kray(4,1,19,19), group=4, pad=9)   (1,4,10,10) f16
         per dir d: kernel has 1's at offsets (k*sr,k*sc), k=1..9, so ray4[d]
         counts missing corners back along the diagonal -> >0 on ray cells.
  ray  = ReduceMax(ray4, axis=1) ; rayb = Greater(ray,0.5) -> Cast f16  (1,1,10,10)
  cvec = ReduceMax(input, axes=[2,3])          (1,10,1,1) f32 -> f16  grid colour 1-hot
  col  = Mul(rayb, cvec)                        (1,10,10,10) f16  ray painted in colour
  in10 = Slice(input) -> (1,10,10,10) f16
  out10= Max(in10, col)                         (1,10,10,10) f16
  out  = Pad(out10, .., 20,20)                  (1,10,30,30) f16  FREE output
Output dtype f16 (harness thresholds >0); all values are small integers, exact.
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task168.onnx"
TASK = 168
DIRS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def build():
    # detection kernel (4,1,3,3): centre -9, the 3 L neighbours +1.
    Kdet = np.zeros((4, 1, 3, 3), np.float32)
    for di, (sr, sc) in enumerate(DIRS):
        Kdet[di, 0, 1, 1] = -9.0
        for (dr, dc) in [(-sr, 0), (0, -sc), (-sr, -sc)]:
            Kdet[di, 0, 1 + dr, 1 + dc] += 1.0
    # ray kernel grouped (4,1,10,10): channel d has a 9-tap diagonal line.
    # Per direction the conv uses its own asymmetric pads so the same 10x10
    # kernel lands the taps at offsets (k*sr,k*sc) k=1..9 (see PADS below).
    # ray_d[y,x] = OR_k det_d[y-k*sr, x-k*sc];  out[y,x]=sum K[a,b] det[y+a-pt,x+b-pl]
    # so we need a = pt - k*sr in [0,9], b = pl - k*sc in [0,9].
    PADS = {}            # dir -> (pt, pl, pb, pr)
    Kray = np.zeros((4, 1, 10, 10), np.float32)
    for di, (sr, sc) in enumerate(DIRS):
        pt = 9 if sr > 0 else 0
        pl = 9 if sc > 0 else 0
        pb = 9 - pt
        pr = 9 - pl
        PADS[di] = (pt, pl, pb, pr)
        for k in range(1, 10):
            a = pt - k * sr
            b = pl - k * sc
            Kray[di, 0, a, b] = 1.0

    inits = [
        numpy_helper.from_array(np.array(0.5, np.float16), "c05"),
        numpy_helper.from_array(np.array(2.5, np.float16), "c25"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "rng"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.int8).reshape(1, 10, 1, 1), "rngi"),
        numpy_helper.from_array(np.array(-1, np.int8), "neg1i"),
        helper.make_tensor("st0", TensorProto.INT64, [4], [0, 0, 0, 0]),
        helper.make_tensor("en0", TensorProto.INT64, [4], [1, 1, 10, 10]),
        helper.make_tensor("ax0", TensorProto.INT64, [4], [0, 1, 2, 3]),
        helper.make_tensor("pads", TensorProto.INT64, [8],
                           [0, 0, 0, 0, 0, 0, 20, 20]),
    ]
    # per-direction detection (1,1,3,3) and ray (1,1,10,10) kernels
    for di in range(4):
        inits.append(numpy_helper.from_array(
            Kdet[di:di + 1].astype(np.float16), f"Kd{di}"))
        inits.append(numpy_helper.from_array(
            Kray[di:di + 1].astype(np.float16), f"Kr{di}"))

    nodes = [
        # present mask Ms (1,1,10,10) = 1 - background channel (10x10 crop)
        helper.make_node("Slice", ["input", "st0", "en0", "ax0"], ["bg32"]),
        helper.make_node("Cast", ["bg32"], ["bg"], to=TensorProto.FLOAT16),
        helper.make_node("Sub", ["one", "bg"], ["Ms"]),
        # grid-colour scalar C = max colour index present (cheap reductions)
        helper.make_node("ReduceMax", ["input"], ["cvec32"], axes=[2, 3],
                         keepdims=1),
        helper.make_node("Cast", ["cvec32"], ["cvec"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["cvec", "rng"], ["cv"]),
        helper.make_node("ReduceMax", ["cv"], ["C"], keepdims=1),
    ]
    # per-direction: detect missing corner (3x3 conv) then shoot the diagonal
    # ray (10x10 conv with direction-specific asymmetric pads).
    raynames = []
    for di in range(4):
        pt, pl, pb, pr = PADS[di]
        nodes.append(helper.make_node(
            "Conv", ["Ms", f"Kd{di}"], [f"det{di}"],
            kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Greater", [f"det{di}", "c25"], [f"dm{di}"]))
        nodes.append(helper.make_node(
            "Cast", [f"dm{di}"], [f"db{di}"], to=TensorProto.FLOAT16))
        nodes.append(helper.make_node(
            "Conv", [f"db{di}", f"Kr{di}"], [f"r{di}"],
            kernel_shape=[10, 10], pads=[pt, pl, pb, pr]))
        raynames.append(f"r{di}")
    nodes += [
        # union of object cells and the 4 directional rays (single colour/grid)
        helper.make_node("Max", raynames + ["Ms"], ["uni"]),
        helper.make_node("Greater", ["uni", "c05"], ["unim"]),
        helper.make_node("Cast", ["unim"], ["unif"], to=TensorProto.FLOAT16),
        # index plane: coloured cells -> C, background -> 0
        helper.make_node("Mul", ["unif", "C"], ["idxf"]),
        helper.make_node("Cast", ["idxf"], ["idx"], to=TensorProto.INT8),
        # pad int8 index with sentinel -1 (matches no channel), then decode
        helper.make_node("Pad", ["idx", "pads", "neg1i"], ["idxp"]),
        helper.make_node("Equal", ["idxp", "rngi"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t168_ltromino_rays",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task168.json"))
    H = W = 10

    def shift(a, sr, sc):
        out = np.zeros_like(a)
        rs = slice(max(sr, 0), H + min(sr, 0))
        rd = slice(max(-sr, 0), H + min(-sr, 0))
        cs = slice(max(sc, 0), W + min(sc, 0))
        cd = slice(max(-sc, 0), W + min(-sc, 0))
        out[rs, cs] = a[rd, cd]
        return out

    bad = 0
    total = 0
    for split in ("train", "test", "arc-gen"):
        for e in task[split]:
            total += 1
            inp = np.array(e["input"])
            M = (inp > 0).astype(np.float32)
            color = inp.max()
            rays = np.zeros((H, W), bool)
            for (sr, sc) in DIRS:
                empty = (M == 0)
                n1 = shift(M, sr, 0)
                n2 = shift(M, 0, sc)
                n3 = shift(M, sr, sc)
                det = empty & (n1 > 0) & (n2 > 0) & (n3 > 0)
                acc = np.zeros((H, W), np.float32)
                for k in range(1, 10):
                    acc += shift(det.astype(np.float32), sr * k, sc * k)
                rays |= acc > 0
            out = inp.copy().astype(np.int64)
            out[rays] = color
            if not np.array_equal(out, np.array(e["output"])):
                bad += 1
    print(f"numpy rule: {bad} wrong of {total}")
    return bad == 0


def main():
    assert verify_numpy(), "numpy rule failed"
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"score_model: wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    assert wrong == 0, "ORT mismatch"
    assert (mem + params) < 20403, "not smaller than current"


if __name__ == "__main__":
    main()
