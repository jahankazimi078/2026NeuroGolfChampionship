#!/usr/bin/env python3
"""Task 370 minimal rebuild: diagonal stamping of a shape in the seed color.

Rule (verified 266/266 in numpy): the grid has a background color (the most
common color), a 'shape' (the 2nd-most-common color, >=4 cells, in a small
3x3..5x5 bounding box, solid or outline) and a single 'seed' cell of a third
color placed diagonally adjacent to one corner of the shape's bounding box.
The seed indicates a diagonal direction (dy,dx) in {-1,+1}^2 (sign of seed
relative to the shape centroid). The shape is tiled repeatedly along that
diagonal in the seed color: copy k (k>=1) is the shape translated by
k*(dy*s, dx*s), where the step s = bbox_height h if the trailing bbox corner
cell is filled (solid shapes) else h-1 (outline shapes, so copies touch with
no gap). Copies are clipped to the grid. At most 4 copies ever appear.

Graph (opset 12): all geometry derived with coordinate ReduceMin/Max/Sum;
diagonal shifts implemented as MatMul against computed one-hot shift matrices
P(t)[i,j] = (i == j + t); tiling done by doubling (k=1; |k=1,2; |k=1..4).
Final assembly per channel: out[c] = input[c] + (seedw[c]-bgw[c])*stamped, > 0.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task370.onnx"
TASK = 370
N = 30


def build():
    f = lambda a, n: numpy_helper.from_array(np.asarray(a, np.float16), n)
    i64 = lambda a, n: numpy_helper.from_array(np.asarray(a, np.int64), n)

    idx = np.arange(N, dtype=np.float16)
    init = [
        f(idx.reshape(N, 1), "rowv"),   # (30,1) row coords
        f(idx.reshape(1, N), "colv"),   # (1,30) col coords
        f(100.0, "BIG"),
        f(1.0, "one"),
        f(2.0, "two"),
        f(4.0, "four"),
        f(0.0, "zero"),
        f(0.5, "half"),
        numpy_helper.from_array(np.arange(10, dtype=np.float16).reshape(1, 10), "ar10"),
        numpy_helper.from_array(np.asarray(0.0, np.float32), "zerof"),
        i64([N, N], "sh_30_30"),
        i64([1, 10, 1, 1], "rolew_sh"),
        i64([1, 1, N, N], "sh_1130"),
    ]

    nodes = []

    def nd(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))

    # ---- counts -> seed/shape channel indices -> Gather masks (no big intermediate) ----
    nd("ReduceSum", ["input"], ["cntf"], axes=[2, 3], keepdims=0)   # (1,10) f32 (free input)
    nd("Cast", ["cntf"], ["cnt"], to=TensorProto.FLOAT16)          # (1,10) fp16
    nd("ReduceMax", ["cnt"], ["maxc"], axes=[1], keepdims=0)        # (1,)
    nd("Equal", ["cnt", "one"], ["seedw_b"])                       # (1,10) bool
    nd("Cast", ["seedw_b"], ["seedw"], to=TensorProto.FLOAT16)
    nd("GreaterOrEqual", ["cnt", "four"], ["ge4"])
    nd("Less", ["cnt", "maxc"], ["ltmax"])
    nd("And", ["ge4", "ltmax"], ["shapew_b"])
    nd("Cast", ["shapew_b"], ["shapew"], to=TensorProto.FLOAT16)   # (1,10)
    # channel indices = sum(weight * arange10)
    nd("Mul", ["seedw", "ar10"], ["seedwi"])
    nd("ReduceSum", ["seedwi"], ["seed_idxf"], axes=[1], keepdims=0)  # ()
    nd("Cast", ["seed_idxf"], ["seed_idx"], to=TensorProto.INT64)
    nd("Mul", ["shapew", "ar10"], ["shapewi"])
    nd("ReduceSum", ["shapewi"], ["shape_idxf"], axes=[1], keepdims=0)
    nd("Cast", ["shape_idxf"], ["shape_idx"], to=TensorProto.INT64)
    # Gather the seed/shape planes directly -> (1,30,30) f32 -> fp16 -> (30,30)
    nd("Gather", ["input", "seed_idx"], ["seedg"], axis=1)         # (1,30,30) f32
    nd("Cast", ["seedg"], ["seedg_h"], to=TensorProto.FLOAT16)     # (1,30,30) fp16
    nd("Reshape", ["seedg_h", "sh_30_30"], ["seed_mask"])         # (30,30) fp16
    nd("Gather", ["input", "shape_idx"], ["shapeg"], axis=1)
    nd("Cast", ["shapeg"], ["shapeg_h"], to=TensorProto.FLOAT16)
    nd("Reshape", ["shapeg_h", "sh_30_30"], ["shape_mask"])
    # present (1,1,30,30) bool from free input
    nd("ReduceSum", ["input"], ["present4"], axes=[1], keepdims=1)  # (1,1,30,30) f32
    nd("Greater", ["present4", "zerof"], ["pres_b4"])             # (1,1,30,30) bool

    # ---- shape bbox via 1D projections (cheap, (30,1)/(1,30) tensors) ----
    # row projection: rproj (30,1) = max over cols ; cproj (1,30) = max over rows
    nd("ReduceMax", ["shape_mask"], ["rproj"], axes=[1], keepdims=1)  # (30,1)
    nd("ReduceMax", ["shape_mask"], ["cproj"], axes=[0], keepdims=1)  # (1,30)
    # row coords where present else BIG / -BIG
    def extent(proj, coords, pref):
        # proj>0 -> coords else BIG (for min), -BIG (for max)
        nd("Greater", [proj, "zero"], [pref + "_pb"])
        nd("Cast", [pref + "_pb"], [pref + "_pf"], to=TensorProto.FLOAT16)
        nd("Sub", ["one", pref + "_pf"], [pref + "_npf"])
        nd("Mul", [pref + "_npf", "BIG"], [pref + "_big"])
        nd("Mul", [coords, pref + "_pf"], [pref + "_cm"])
        nd("Add", [pref + "_cm", pref + "_big"], [pref + "_fmin"])
        nd("ReduceMin", [pref + "_fmin"], [pref + "_lo"], keepdims=0)
        nd("Sub", [pref + "_cm", pref + "_big"], [pref + "_fmax"])
        nd("ReduceMax", [pref + "_fmax"], [pref + "_hi"], keepdims=0)
    extent("rproj", "rowv", "r")
    extent("cproj", "colv", "c")
    # y0=r_lo, y1=r_hi, x0=c_lo, x1=c_hi
    nd("Identity", ["r_lo"], ["y0"])
    nd("Identity", ["r_hi"], ["y1"])
    nd("Identity", ["c_lo"], ["x0"])
    nd("Identity", ["c_hi"], ["x1"])
    nd("Sub", ["y1", "y0"], ["hm1"])
    nd("Add", ["hm1", "one"], ["h"])
    # centroid via projections: cy = sum(rowv*rproj_bin)/n ... use rproj count per row
    # simpler: cy = (y0+y1)/2 ; cx = (x0+x1)/2  (bbox center, sufficient for sign test)
    nd("Add", ["y0", "y1"], ["ysum"])
    nd("Mul", ["ysum", "half"], ["cy"])
    nd("Add", ["x0", "x1"], ["xsum"])
    nd("Mul", ["xsum", "half"], ["cx"])
    # seed coords via projections of seed_mask
    nd("ReduceMax", ["seed_mask"], ["srproj"], axes=[1], keepdims=1)  # (30,1)
    nd("ReduceMax", ["seed_mask"], ["scproj"], axes=[0], keepdims=1)  # (1,30)
    nd("Mul", ["srproj", "rowv"], ["sdR"])     # (30,1)
    nd("ReduceSum", ["sdR"], ["sy"], keepdims=0)
    nd("Mul", ["scproj", "colv"], ["sdC"])     # (1,30)
    nd("ReduceSum", ["sdC"], ["sx"], keepdims=0)
    # dy/dx signs
    nd("Greater", ["sy", "cy"], ["dyb"])
    nd("Cast", ["dyb"], ["dyf"], to=TensorProto.FLOAT16)
    nd("Mul", ["dyf", "two"], ["dy2"])
    nd("Sub", ["dy2", "one"], ["dy"])
    nd("Greater", ["sx", "cx"], ["dxb"])
    nd("Cast", ["dxb"], ["dxf"], to=TensorProto.FLOAT16)
    nd("Mul", ["dxf", "two"], ["dx2"])
    nd("Sub", ["dx2", "one"], ["dx"])

    # trailing corner (tcy,tcx)
    nd("Where", ["dyb", "y1", "y0"], ["tcy"])
    nd("Where", ["dxb", "x1", "x0"], ["tcx"])
    # cornerfilled = shape_mask[tcy, tcx] via two cheap Gathers
    nd("Cast", ["tcy"], ["tcy_i"], to=TensorProto.INT64)
    nd("Cast", ["tcx"], ["tcx_i"], to=TensorProto.INT64)
    nd("Gather", ["shape_mask", "tcy_i"], ["crow"], axis=0)     # (30,) fp16
    nd("Gather", ["crow", "tcx_i"], ["cornerfilled"], axis=0)   # () fp16
    nd("Equal", ["cornerfilled", "zero"], ["cf0_b"])
    nd("Cast", ["cf0_b"], ["cf0"], to=TensorProto.FLOAT16)
    nd("Sub", ["h", "cf0"], ["s"])              # step magnitude
    nd("Mul", ["dy", "s"], ["ay"])
    nd("Mul", ["dx", "s"], ["ax"])

    # ---- diagonal tiling via repeated single-step shift (k=1..4) ----
    # Build row-shift Pry(ay)[a,b]=1 if a==b+ay  and col-shift Pc(ax)[a,b]=1 if b==a+ax
    nd("Add", ["colv", "ay"], ["pry_cb"])        # (1,30)
    nd("Equal", ["rowv", "pry_cb"], ["pry_b"])   # (30,30)
    nd("Cast", ["pry_b"], ["Pry"], to=TensorProto.FLOAT16)
    nd("Add", ["rowv", "ax"], ["pc_rb"])         # (30,1)
    nd("Equal", ["colv", "pc_rb"], ["pc_b"])     # (30,30)
    nd("Cast", ["pc_b"], ["Pc"], to=TensorProto.FLOAT16)

    # 2-step shift matrices via self-matmul (Pry2 = Pry@Pry, Pc2 = Pc@Pc)
    nd("MatMul", ["Pry", "Pry"], ["Pry2"])
    nd("MatMul", ["Pc", "Pc"], ["Pc2"])

    def shift(M, pry, pc, name):
        nd("MatMul", [pry, M], [name + "_t"])
        nd("MatMul", [name + "_t", pc], [name])

    # doubling: s1 (k=1); d1 = max(s1, shift(s1)) (k=1,2); tile = max(d1, shift2(d1)) (k=1..4)
    shift("shape_mask", "Pry", "Pc", "s1")            # k=1
    shift("s1", "Pry", "Pc", "s1b")                   # k=2
    nd("Max", ["s1", "s1b"], ["d1"])                  # k=1,2
    shift("d1", "Pry2", "Pc2", "d1b")                 # k=3,4
    nd("Max", ["d1", "d1b"], ["tile"])                # k=1..4
    # stamped = (tile>0) AND present  (keep in-grid) -> (1,1,30,30) bool
    nd("Greater", ["tile", "zero"], ["tilepos"])      # (30,30) bool
    nd("Reshape", ["tilepos", "sh_1130"], ["tilepos4"])  # (1,1,30,30) bool
    nd("And", ["tilepos4", "pres_b4"], ["stamped4"])  # (1,1,30,30) bool
    nd("Cast", ["seedw_b"], ["seedw_f"], to=TensorProto.FLOAT)  # (1,10) f32
    nd("Reshape", ["seedw_f", "rolew_sh"], ["seedw4"])      # (1,10,1,1) f32
    # output = where(stamped, seed-channel onehot, FREE input) -> FREE output (f32)
    nd("Where", ["stamped4", "seedw4", "input"], ["output"])

    graph = helper.make_graph(
        nodes, "t370_diag_stamp",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, N, N])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, N, N])],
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
