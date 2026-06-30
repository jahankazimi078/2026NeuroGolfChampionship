#!/usr/bin/env python3
"""Task 170 minimal rebuild: legend-masked-by-downscaled-pattern.

Rule (verified 266/266 in numpy): the grid holds (a) a small NxN legend block of
distinct colors 1-9 (every cell nonzero, neighbours differ) and (b) a large
single-color "pattern" of NxN blocks of size bh x bw. The output is N x N:
out[r,c] = legend[r,c] if the pattern's (r,c) block is filled, else color 0.

Localization is purely local/static (no connected-components needed):
  * a cell is a LEGEND cell iff it is nonzero AND some 4-neighbour is a different
    nonzero colour (pattern blocks are uniform / separated by gaps, so their cells
    never have a differing-nonzero neighbour). This identifies the legend bbox.
  * pattern colour = dominant nonzero colour OUTSIDE the legend bbox.
  * bh = pattern_height // N, bw = pattern_width // N.
  * out[r,c] = legend(kr0+r,kc0+c) if pattern(pr0+r*bh,pc0+c*bw) else 0, for r,c<N;
    cells with r>=N or c>=N are emitted as sentinel 255 -> no channel -> empty.

Graph (opset 12, ir_version 8). All intermediates uint8/bool/int (30x30 or tiny).
Output is BOOL one-hot (free). Channel ch fires iff outcolor==ch.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task170.onnx"
TASK = 170
N = 4  # max legend dimension


def c_i64(v, name):
    return numpy_helper.from_array(np.array(v, np.int64), name)


def build():
    init = []
    nodes = []

    def add_init(arr, name):
        init.append(numpy_helper.from_array(arr, name))
        return name

    # ---- channel-id and nonzero mask (via 1x1 Conv to avoid big fp32) ------
    # cid = sum_c c * X[:,c]  via Conv weight (1,10,1,1)=[0..9]
    add_init(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "wcid")
    nodes.append(helper.make_node("Conv", ["input", "wcid"], ["cidf"]))  # (1,1,30,30)
    nodes.append(helper.make_node("Cast", ["cidf"], ["cidc"], to=TensorProto.UINT8))
    add_init(np.array([30, 30], np.int64), "sh3030")
    nodes.append(helper.make_node("Reshape", ["cidc", "sh3030"], ["cid2"]))  # (30,30) uint8

    # nz = (sum over channels 1..9) > 0  via Conv weight [0,1,1,...,1]
    add_init(np.array([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1), "wnz")
    nodes.append(helper.make_node("Conv", ["input", "wnz"], ["nzf"]))  # (1,1,30,30)
    add_init(np.array(0.0, np.float32), "zerof")
    nodes.append(helper.make_node("Greater", ["nzf", "zerof"], ["nz3"]))  # (1,1,30,30) bool
    nodes.append(helper.make_node("Reshape", ["nz3", "sh3030"], ["nz"]))  # (30,30) bool

    # ---- legend mask via 4 shifts -----------------------------------------
    # shift(a, dy, dx): out[i,j] = a[i-dy, j-dx], zero fill, keep 30x30.
    # implemented with Slice + Pad on a single sentinel-coded grid `cs`:
    #   cs = nz ? cid : 250   (empty/background -> 250, never matches colour 0..9)
    # a cell is a legend cell iff  cs<10  and some neighbour has  cs_shift<10  and
    #   cs != cs_shift  (different nonzero colour).
    add_init(np.array(250, np.uint8), "sent250")
    nodes.append(helper.make_node("Where", ["nz", "cid2", "sent250"], ["cs"]))  # (30,30) uint8
    add_init(np.array(10, np.uint8), "ten_u")
    nodes.append(helper.make_node("Less", ["cs", "ten_u"], ["csnz"]))           # (30,30) bool (==nz)

    km_terms = []
    for k, (dy, dx) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
        rs, re = 0, 30
        c0, ce = 0, 30
        pad_top = pad_bot = pad_left = pad_right = 0
        if dy == 1:
            re = 29; pad_top = 1
        elif dy == -1:
            rs = 1; pad_bot = 1
        if dx == 1:
            ce = 29; pad_left = 1
        elif dx == -1:
            c0 = 1; pad_right = 1
        sname = f"ss{k}"; ename = f"se{k}"; axn = f"sa{k}"
        add_init(np.array([rs, c0], np.int64), sname)
        add_init(np.array([re, ce], np.int64), ename)
        add_init(np.array([0, 1], np.int64), axn)
        pname = f"pd{k}"
        add_init(np.array([pad_top, pad_left, pad_bot, pad_right], np.int64), pname)
        # shift cs (constant pad 250 -> wrapped edges count as empty)
        nodes.append(helper.make_node("Slice", ["cs", sname, ename, axn], [f"cssl{k}"]))
        nodes.append(helper.make_node("Pad", [f"cssl{k}", pname, "sent250"], [f"ncs{k}"], mode="constant"))
        nodes.append(helper.make_node("Less", [f"ncs{k}", "ten_u"], [f"nnz{k}"]))      # neighbour nz
        nodes.append(helper.make_node("Equal", ["cs", f"ncs{k}"], [f"eq{k}"]))         # same colour
        nodes.append(helper.make_node("Not", [f"eq{k}"], [f"diff{k}"]))                # differs
        nodes.append(helper.make_node("And", [f"nnz{k}", f"diff{k}"], [f"km{k}"]))     # bool
        km_terms.append(f"km{k}")
    nodes.append(helper.make_node("Or", [km_terms[0], km_terms[1]], ["kmA"]))
    nodes.append(helper.make_node("Or", [km_terms[2], km_terms[3]], ["kmB"]))
    nodes.append(helper.make_node("Or", ["kmA", "kmB"], ["kmAB"]))
    nodes.append(helper.make_node("And", ["kmAB", "csnz"], ["keymask"]))   # (30,30) bool
    nodes.append(helper.make_node("Cast", ["keymask"], ["keyf"], to=TensorProto.INT32))  # (30,30) int32

    # ---- legend bbox kr0,kr1,kc0,kc1 --------------------------------------
    # rowk = max over cols (keyf) ; colk = max over rows  (int32)
    nodes.append(helper.make_node("ReduceMax", ["keyf"], ["rowk"], axes=[1], keepdims=0))  # (30,)
    nodes.append(helper.make_node("ReduceMax", ["keyf"], ["colk"], axes=[0], keepdims=0))  # (30,)
    # weighted argmax to pick first / last true index
    add_init((30 - np.arange(30)).astype(np.int32), "Wfirst")
    add_init((np.arange(30) + 1).astype(np.int32), "Wlast")
    for vec, out0, out1 in [("rowk", "kr0", "kr1"), ("colk", "kc0", "kc1")]:
        nodes.append(helper.make_node("Mul", [vec, "Wfirst"], [out0 + "w"]))
        nodes.append(helper.make_node("ArgMax", [out0 + "w"], [out0], axis=0, keepdims=0))  # () int64
        nodes.append(helper.make_node("Mul", [vec, "Wlast"], [out1 + "w"]))
        nodes.append(helper.make_node("ArgMax", [out1 + "w"], [out1], axis=0, keepdims=0))

    # legend size N = kr1-kr0+1 (scalar int64)
    nodes.append(helper.make_node("Sub", ["kr1", "kr0"], ["nsm1"]))
    nodes.append(helper.make_node("Add", ["nsm1", "one_s"], ["nsz"]))
    add_init(np.array(1, np.int64), "one_s")

    # ---- pattern colour = global dominant nonzero colour -------------------
    # counts_c = ReduceSum(input) over n,h,w  (input is FREE); zero colour 0.
    nodes.append(helper.make_node("ReduceSum", ["input"], ["ccount"], axes=[0, 2, 3], keepdims=0))  # (10,)
    add_init(np.array([0] + [1] * 9, np.float32), "nz0mask")
    nodes.append(helper.make_node("Mul", ["ccount", "nz0mask"], ["ccount9"]))
    nodes.append(helper.make_node("ArgMax", ["ccount9"], ["pc"], axis=0, keepdims=0))  # () int64 colour

    # ---- pattern mask: (cid2==pc) & nz & not-in-legend-bbox ----------------
    add_init(np.arange(30, dtype=np.int64), "Ri")
    nodes.append(helper.make_node("GreaterOrEqual", ["Ri", "kr0"], ["rge"]))
    nodes.append(helper.make_node("LessOrEqual", ["Ri", "kr1"], ["rle"]))
    nodes.append(helper.make_node("And", ["rge", "rle"], ["rin"]))   # (30,) bool rows
    nodes.append(helper.make_node("GreaterOrEqual", ["Ri", "kc0"], ["cge"]))
    nodes.append(helper.make_node("LessOrEqual", ["Ri", "kc1"], ["cle"]))
    nodes.append(helper.make_node("And", ["cge", "cle"], ["cin"]))   # (30,) bool cols
    add_init(np.array([30, 1], np.int64), "sh301")
    add_init(np.array([1, 30], np.int64), "sh130")
    nodes.append(helper.make_node("Reshape", ["rin", "sh301"], ["rin2"]))
    nodes.append(helper.make_node("Reshape", ["cin", "sh130"], ["cin2"]))
    nodes.append(helper.make_node("And", ["rin2", "cin2"], ["inkey"]))  # (30,30) bool
    nodes.append(helper.make_node("Not", ["inkey"], ["outkey"]))
    nodes.append(helper.make_node("Cast", ["pc"], ["pcu"], to=TensorProto.UINT8))
    nodes.append(helper.make_node("Equal", ["cid2", "pcu"], ["iscp"]))   # (30,30) bool
    nodes.append(helper.make_node("And", ["iscp", "nz"], ["iscpz"]))
    nodes.append(helper.make_node("And", ["iscpz", "outkey"], ["patt"]))  # (30,30) bool
    nodes.append(helper.make_node("Cast", ["patt"], ["pattf"], to=TensorProto.INT32))

    # pattern bbox pr0,pr1,pc0,pc1
    nodes.append(helper.make_node("ReduceMax", ["pattf"], ["prow"], axes=[1], keepdims=0))
    nodes.append(helper.make_node("ReduceMax", ["pattf"], ["pcol"], axes=[0], keepdims=0))
    for vec, out0, out1 in [("prow", "pr0", "pr1"), ("pcol", "pc0_", "pc1_")]:
        nodes.append(helper.make_node("Mul", [vec, "Wfirst"], [out0 + "w"]))
        nodes.append(helper.make_node("ArgMax", [out0 + "w"], [out0], axis=0, keepdims=0))
        nodes.append(helper.make_node("Mul", [vec, "Wlast"], [out1 + "w"]))
        nodes.append(helper.make_node("ArgMax", [out1 + "w"], [out1], axis=0, keepdims=0))

    # bh = (pr1-pr0+1)//N ; bw = (pc1-pc0+1)//N
    nodes.append(helper.make_node("Sub", ["pr1", "pr0"], ["phm1"]))
    nodes.append(helper.make_node("Add", ["phm1", "one_s"], ["ph"]))
    nodes.append(helper.make_node("Div", ["ph", "nsz"], ["bh"]))
    nodes.append(helper.make_node("Sub", ["pc1_", "pc0_"], ["pwm1"]))
    nodes.append(helper.make_node("Add", ["pwm1", "one_s"], ["pw"]))
    nodes.append(helper.make_node("Div", ["pw", "nsz"], ["bw"]))

    # ---- gather 4x4 -------------------------------------------------------
    add_init(np.arange(N, dtype=np.int64), "r4")               # (4,)
    add_init(np.array([N, 1], np.int64), "sh41")
    add_init(np.array([1, N], np.int64), "sh14")
    # key row idx = kr0 + r4 ; key col idx = kc0 + r4
    nodes.append(helper.make_node("Add", ["r4", "kr0"], ["kri"]))   # (4,)
    nodes.append(helper.make_node("Add", ["r4", "kc0"], ["kci"]))
    # broadcast to (4,4): kr2=(4,1), kc2=(1,4)
    nodes.append(helper.make_node("Reshape", ["kri", "sh41"], ["kri2"]))
    nodes.append(helper.make_node("Reshape", ["kci", "sh14"], ["kci2"]))
    add_init(np.array([N, N], np.int64), "sh44")
    add_init(np.zeros((N, N), np.int64), "z44")
    nodes.append(helper.make_node("Add", ["kri2", "z44"], ["krg"]))  # (4,4)
    nodes.append(helper.make_node("Add", ["kci2", "z44"], ["kcg"]))  # (4,4)
    add_init(np.array([N, N, 1], np.int64), "sh441")
    nodes.append(helper.make_node("Reshape", ["krg", "sh441"], ["krg1"]))
    nodes.append(helper.make_node("Reshape", ["kcg", "sh441"], ["kcg1"]))
    nodes.append(helper.make_node("Concat", ["krg1", "kcg1"], ["keyidx"], axis=2))  # (4,4,2)
    nodes.append(helper.make_node("GatherND", ["cid2", "keyidx"], ["keycolor"]))     # (4,4) uint8

    # pattern idx = pr0 + r4*bh ; pc0 + r4*bw
    nodes.append(helper.make_node("Mul", ["r4", "bh"], ["rbh"]))
    nodes.append(helper.make_node("Add", ["rbh", "pr0"], ["pri"]))
    nodes.append(helper.make_node("Mul", ["r4", "bw"], ["rbw"]))
    nodes.append(helper.make_node("Add", ["rbw", "pc0_"], ["pci"]))
    nodes.append(helper.make_node("Reshape", ["pri", "sh41"], ["pri2"]))
    nodes.append(helper.make_node("Reshape", ["pci", "sh14"], ["pci2"]))
    nodes.append(helper.make_node("Add", ["pri2", "z44"], ["prg"]))
    nodes.append(helper.make_node("Add", ["pci2", "z44"], ["pcg"]))
    nodes.append(helper.make_node("Reshape", ["prg", "sh441"], ["prg1"]))
    nodes.append(helper.make_node("Reshape", ["pcg", "sh441"], ["pcg1"]))
    nodes.append(helper.make_node("Concat", ["prg1", "pcg1"], ["pidx"], axis=2))     # (4,4,2)
    nodes.append(helper.make_node("Cast", ["patt"], ["pattu"], to=TensorProto.UINT8))
    nodes.append(helper.make_node("GatherND", ["pattu", "pidx"], ["pmasku"]))         # (4,4) uint8
    nodes.append(helper.make_node("Cast", ["pmasku"], ["pmask"], to=TensorProto.BOOL))  # (4,4)

    # valid = (r4<N_legend) outer
    nodes.append(helper.make_node("Less", ["r4", "nsz"], ["rvalid"]))   # (4,) bool
    nodes.append(helper.make_node("Reshape", ["rvalid", "sh41"], ["rv2"]))
    nodes.append(helper.make_node("Reshape", ["rvalid", "sh14"], ["cv2"]))
    nodes.append(helper.make_node("And", ["rv2", "cv2"], ["valid"]))    # (4,4) bool

    # outcolor: where(pmask, keycolor, 0); where(valid, that, 255)
    add_init(np.zeros((N, N), np.uint8), "zero44u")
    add_init(np.full((N, N), 255, np.uint8), "sent44")
    nodes.append(helper.make_node("Where", ["pmask", "keycolor", "zero44u"], ["oc0"]))   # (4,4) uint8
    nodes.append(helper.make_node("Where", ["valid", "oc0", "sent44"], ["outcolor"]))    # (4,4) uint8

    # ---- one-hot output ---------------------------------------------------
    # outcolor (4,4) -> (1,1,4,4); compare to channel ids (1,10,1,1) -> (1,10,4,4)
    add_init(np.array([1, 1, N, N], np.int64), "sh114")
    nodes.append(helper.make_node("Reshape", ["outcolor", "sh114"], ["oc4"]))     # (1,1,4,4)
    add_init(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "chids")
    nodes.append(helper.make_node("Equal", ["oc4", "chids"], ["onehot44"]))       # (1,10,4,4) bool
    nodes.append(helper.make_node("Cast", ["onehot44"], ["onehot44u"], to=TensorProto.UINT8))
    # pad to (1,10,30,30): pads for 4D = [0,0,0,0, 0,0,26,26]
    add_init(np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "padout")
    add_init(np.array(0, np.uint8), "zerou")
    nodes.append(helper.make_node("Pad", ["onehot44u", "padout", "zerou"], ["output"], mode="constant"))

    graph = helper.make_graph(
        nodes, "t170_legend_mask",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])],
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
