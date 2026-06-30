#!/usr/bin/env python3
"""Task 080 minimal rebuild: copy the local 3x3/plus motif onto every seed cell.

Rule (verified 231/231 on all <=30x30 train+test+arc-gen; 31x31 examples are
skipped by the harness):
  The grid is a lattice of b x b cells separated by 1-pixel gridlines of a
  separator color (the most-frequent non-zero color). One cell-region holds a
  full "motif": a center-colored cell surrounded (orthogonally = plus, or in a
  full 3x3 = block) by other colors. Other isolated center-colored cells (seeds)
  appear elsewhere. The output stamps the SAME motif (all its colors, in the same
  relative arrangement) centered on every seed.

Self-referential, translation-equivariant formulation (no template search):
  - sep   = argmax color count over channels 1..9
  - nzm   = presence of any motif color (channels 1..9 except sep)
  - pitch = block+1, block = index of first full separator row in {2,3,4}
  - center cells = motif pixels whose 4 cell-neighbours (at +-pitch) are all
    motif-present (Conv with a plus kernel, dilation=pitch)
  - S     = mask of the center COLOUR (every cell of that colour, incl. seeds)
  - present[o][c] = does some seed q have colour c at q+o  (sum_q S(q)*oh_c(q+o))
  - paint_c(x)    = OR over the 9 cell-offsets o of  S(x-o) AND present[o][c]
  Shifts of S are produced by a Conv with a 9-channel identity kernel
  (dilation=pitch); present/paint are MatMuls of the flattened maps; the result
  is gated by an indicator that the candidate pitch is the true one, then OR'd
  into the input one-hot and masked to the real grid region.

Output is bool (free).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task080.onnx"
TASK = 80

# 9 cell offsets in fixed order (row-major over {-1,0,1}^2)
OFFS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
PITCHES = [3, 4, 5]            # block size 2,3,4 -> pitch 3,4,5
BLOCK_ROW = {3: 2, 4: 3, 5: 4}  # first full separator row index per pitch


def build():
    init = []

    def add(arr, name):
        init.append(numpy_helper.from_array(arr, name))
        return name

    # plus kernel (1,1,3,3): centre 0, 4 orth = 1  -> Conv(dil=p) counts cell-nbrs
    plus = np.zeros((1, 1, 3, 3), np.float32)
    plus[0, 0, 0, 1] = plus[0, 0, 2, 1] = 1.0
    plus[0, 0, 1, 0] = plus[0, 0, 1, 2] = 1.0
    add(plus, "Wplus")

    # 9-channel identity kernel: out channel k has a single 1 at OFFS[k]
    # Conv computes corr: out_k(x) = sum_{dr,dc} W[k,0,dr+1,dc+1]*S(x+(dr-1)*p,...)
    # we want Sshift_k(x) = S(x - o_k). Conv(x) at pos x sums W[k,a,b]*in(x+(a-1)p,(b-1)p)
    # to get in(x - o_k) we need (a-1,b-1) = -o_k -> a = 1-odr, b = 1-odc
    Wsh = np.zeros((9, 1, 3, 3), np.float32)
    for k, (odr, odc) in enumerate(OFFS):
        Wsh[k, 0, 1 - odr, 1 - odc] = 1.0
    add(Wsh, "Wshift")

    add(np.array([10, 900], np.int64), "shp_10_900")
    add(np.array([9, 900], np.int64), "shp_9_900")
    add(np.array([900, 1], np.int64), "shp_900_1")
    add(np.array([1, 10, 30, 30], np.int64), "shp_oh")
    add(np.array(3.5, np.float32), "thr35")
    add(np.array(0.5, np.float32), "half")
    add(np.array(0.0, np.float32), "zero")
    # selector to drop channel0 + separator from motif presence handled via slice
    add(np.array([1], np.int64), "i1")
    add(np.array([10], np.int64), "i10")
    add(np.array([0], np.int64), "ax0")

    nodes = []

    # ----- separator one-hot (channels 1..9; argmax of per-channel counts) -----
    # counts over channels: ReduceSum input over spatial -> (1,10,1,1)
    nodes.append(helper.make_node("ReduceSum", ["input"], ["counts4"],
                                  axes=[2, 3], keepdims=1))           # (1,10,1,1)
    nodes.append(helper.make_node("Squeeze", ["counts4"], ["counts"],
                                  axes=[0, 2, 3]))                    # (10,)
    # zero out channel 0 so argmax picks among 1..9
    nodes.append(helper.make_node("Slice", ["counts", "i1", "i10", "ax0"],
                                  ["counts1_9"]))                     # (9,)
    nodes.append(helper.make_node("ArgMax", ["counts1_9"], ["sepk"],
                                  axis=0, keepdims=0))                # () index in 0..8
    # sep channel index = sepk + 1 ; build sep one-hot over 10 channels via Equal
    add(np.arange(10, dtype=np.int64), "rng10")
    add(np.array(1, np.int64), "one_i64")
    nodes.append(helper.make_node("Add", ["sepk", "one_i64"], ["sepidx"]))
    nodes.append(helper.make_node("Equal", ["rng10", "sepidx"], ["sep_oh_b"]))  # (10,) bool
    nodes.append(helper.make_node("Cast", ["sep_oh_b"], ["sep_oh"],
                                  to=TensorProto.FLOAT))              # (10,)

    # motif selector = 1 for channels 1..9 except sep
    add(np.array([0] + [1] * 9, np.float32), "ch1_9")               # (10,)
    nodes.append(helper.make_node("Sub", ["ch1_9", "sep_oh"], ["motif_sel"]))  # (10,)
    # nzm = sum_c oh_c * motif_sel  > 0  -> (1,1,30,30)
    nodes.append(helper.make_node("Reshape", ["input", "shp_10_900"], ["oh2d"]))  # (10,900)
    nodes.append(helper.make_node("MatMul", ["motif_sel", "oh2d"], ["nzm_flat"]))  # (900,)
    add(np.array([1, 1, 30, 30], np.int64), "shp_1_1_30_30")
    nodes.append(helper.make_node("Reshape", ["nzm_flat", "shp_1_1_30_30"], ["nzm"]))  # (1,1,30,30)
    nodes.append(helper.make_node("Greater", ["nzm", "half"], ["nzm_b"]))
    nodes.append(helper.make_node("Cast", ["nzm_b"], ["nzmf"], to=TensorProto.FLOAT))

    # ingrid = sum over all 10 channels > 0  -> (1,1,30,30)
    nodes.append(helper.make_node("ReduceSum", ["input"], ["ingrid_s"],
                                  axes=[1], keepdims=1))             # (1,1,30,30)
    nodes.append(helper.make_node("Greater", ["ingrid_s", "half"], ["ingrid_b"]))
    nodes.append(helper.make_node("Cast", ["ingrid_b"], ["ingrid"], to=TensorProto.FLOAT))

    # sep map (1,1,30,30): sum_c oh_c * sep_oh
    nodes.append(helper.make_node("MatMul", ["sep_oh", "oh2d"], ["sep_flat"]))  # (900,)
    nodes.append(helper.make_node("Reshape", ["sep_flat", "shp_1_1_30_30"], ["sepmap"]))

    # ---- row-full indicator: per row, all in-grid cells are sep ----
    # full_r = (sepmap + (1-ingrid)) >= 1 for all cols, and row has some grid cell
    add(np.array(1.0, np.float32), "onef")
    nodes.append(helper.make_node("Sub", ["onef", "ingrid"], ["notgrid"]))
    nodes.append(helper.make_node("Add", ["sepmap", "notgrid"], ["sepfull_cell"]))  # >=1 where cell is sep or pad
    nodes.append(helper.make_node("Less", ["sepfull_cell", "half"], ["nonsep_cell"]))  # bool: cell is real non-sep
    nodes.append(helper.make_node("Cast", ["nonsep_cell", ], ["nonsep_f"], to=TensorProto.FLOAT))
    # per row count of nonsep cells; full row -> 0
    nodes.append(helper.make_node("ReduceSum", ["nonsep_f"], ["row_nonsep"],
                                  axes=[3], keepdims=0))             # (1,1,30)
    # also need row has any grid cell
    nodes.append(helper.make_node("ReduceSum", ["ingrid"], ["row_grid"],
                                  axes=[3], keepdims=0))             # (1,1,30)
    # rowfull = (row_nonsep < 0.5) AND (row_grid > 0.5)
    nodes.append(helper.make_node("Less", ["row_nonsep", "half"], ["rf_a"]))
    nodes.append(helper.make_node("Greater", ["row_grid", "half"], ["rf_b"]))
    nodes.append(helper.make_node("And", ["rf_a", "rf_b"], ["rowfull"]))  # (1,1,30) bool
    nodes.append(helper.make_node("Cast", ["rowfull"], ["rowfull_f"], to=TensorProto.FLOAT))
    # gather rowfull at indices 2,3,4
    add(np.array([2, 3, 4], np.int64), "rows234")
    nodes.append(helper.make_node("Squeeze", ["rowfull_f"], ["rf_vec"], axes=[0, 1]))  # (30,)
    nodes.append(helper.make_node("Gather", ["rf_vec", "rows234"], ["rf234"]))  # (3,) values for rows 2,3,4

    # cumulative-or up to each candidate; ind for pitch index j (j=0->p3 row2, etc.)
    # ind0 = rf[0]; ind1 = rf[1]*(1-rf[0]); ind2 = rf[2]*(1-rf[0])*(1-rf[1])
    nodes.append(helper.make_node("Slice", ["rf234", "ax0", "i1", "ax0"], ["rf0"]))   # [0:1]
    add(np.array([2], np.int64), "i2")
    add(np.array([3], np.int64), "i3")
    nodes.append(helper.make_node("Slice", ["rf234", "i1", "i2", "ax0"], ["rf1"]))    # [1:2]
    nodes.append(helper.make_node("Slice", ["rf234", "i2", "i3", "ax0"], ["rf2"]))    # [2:3]
    nodes.append(helper.make_node("Sub", ["onef", "rf0"], ["n0"]))
    nodes.append(helper.make_node("Sub", ["onef", "rf1"], ["n1"]))
    nodes.append(helper.make_node("Mul", ["rf1", "n0"], ["ind1"]))
    nodes.append(helper.make_node("Mul", ["rf2", "n0"], ["ind2a"]))
    nodes.append(helper.make_node("Mul", ["ind2a", "n1"], ["ind2"]))
    IND = {3: "rf0", 4: "ind1", 5: "ind2"}

    # oh transposed once, shared across pitches  (900,10)
    nodes.append(helper.make_node("Transpose", ["oh2d"], ["oh2dT"], perm=[1, 0]))

    # accumulate paint_flat (10,900) across pitches (only true pitch nonzero)
    paint_terms = []
    for p in PITCHES:
        sfx = f"p{p}"
        # cnt = Conv(nzmf, Wplus, dil=p, pad=p)  (1,1,30,30)
        nodes.append(helper.make_node("Conv", ["nzmf", "Wplus"], [f"cnt_{sfx}"],
                                      dilations=[p, p], pads=[p, p, p, p],
                                      kernel_shape=[3, 3]))
        nodes.append(helper.make_node("Greater", [f"cnt_{sfx}", "thr35"], [f"cm_a_{sfx}"]))
        nodes.append(helper.make_node("And", [f"cm_a_{sfx}", "nzm_b"], [f"cm_{sfx}"]))
        nodes.append(helper.make_node("Cast", [f"cm_{sfx}"], [f"cmf_{sfx}"], to=TensorProto.FLOAT))  # (1,1,30,30)
        # is_center[c] = (oh2d (10,900) @ cm_flat (900,1)) > 0  -> (10,1) no big tensor
        nodes.append(helper.make_node("Reshape", [f"cmf_{sfx}", "shp_900_1"], [f"cmflat_{sfx}"]))  # (900,1)
        nodes.append(helper.make_node("MatMul", ["oh2d", f"cmflat_{sfx}"], [f"isc_{sfx}"]))  # (10,1)
        nodes.append(helper.make_node("Greater", [f"isc_{sfx}", "half"], [f"iscb_{sfx}"]))
        nodes.append(helper.make_node("Cast", [f"iscb_{sfx}"], [f"iscf_{sfx}"], to=TensorProto.FLOAT))  # (10,1)
        # S = is_center.T (1,10) @ oh2d (10,900) = (1,900)
        nodes.append(helper.make_node("Transpose", [f"iscf_{sfx}"], [f"iscT_{sfx}"], perm=[1, 0]))  # (1,10)
        nodes.append(helper.make_node("MatMul", [f"iscT_{sfx}", "oh2d"], [f"S_flat_{sfx}"]))  # (1,900)
        nodes.append(helper.make_node("Reshape", [f"S_flat_{sfx}", "shp_1_1_30_30"], [f"S_{sfx}"]))
        nodes.append(helper.make_node("Greater", [f"S_{sfx}", "half"], [f"Sb_{sfx}"]))
        nodes.append(helper.make_node("Cast", [f"Sb_{sfx}"], [f"Sf_{sfx}"], to=TensorProto.FLOAT))  # (1,1,30,30)
        # Sshift9 = Conv(Sf, Wshift) ; Sneg9 = Conv(Sf, Wneg)  -> (1,9,30,30)
        nodes.append(helper.make_node("Conv", [f"Sf_{sfx}", "Wshift"], [f"Ssh_{sfx}"],
                                      dilations=[p, p], pads=[p, p, p, p], kernel_shape=[3, 3]))
        nodes.append(helper.make_node("Reshape", [f"Ssh_{sfx}", "shp_9_900"], [f"Ssh2d_{sfx}"]))  # (9,900)
        # present[o][c] = sum_x Ssh_o(x)*oh_c(x) = Ssh2d (9,900) @ oh2dT (900,10) = (9,10)
        nodes.append(helper.make_node("MatMul", [f"Ssh2d_{sfx}", "oh2dT"], [f"pres_{sfx}"]))  # (9,10)
        nodes.append(helper.make_node("Greater", [f"pres_{sfx}", "half"], [f"presb_{sfx}"]))
        nodes.append(helper.make_node("Cast", [f"presb_{sfx}"], [f"presf0_{sfx}"], to=TensorProto.FLOAT))  # (9,10)
        nodes.append(helper.make_node("Mul", [f"presf0_{sfx}", IND[p]], [f"presf_{sfx}"]))  # gated (9,10)
        # paint_flat (10,900) = present.T (10,9) @ Ssh2d (9,900)
        nodes.append(helper.make_node("Transpose", [f"presf_{sfx}"], [f"presT_{sfx}"], perm=[1, 0]))  # (10,9)
        nodes.append(helper.make_node("MatMul", [f"presT_{sfx}", f"Ssh2d_{sfx}"], [f"paint_flat_{sfx}"]))  # (10,900)
        paint_terms.append(f"paint_flat_{sfx}")

    # sum the three gated paint_flat (only true pitch nonzero)  (10,900)
    nodes.append(helper.make_node("Add", [paint_terms[0], paint_terms[1]], ["pf01"]))
    nodes.append(helper.make_node("Add", ["pf01", paint_terms[2]], ["pf_all"]))  # (10,900)
    nodes.append(helper.make_node("Reshape", ["pf_all", "shp_oh"], ["paint_all"]))  # (1,10,30,30)
    nodes.append(helper.make_node("Mul", ["paint_all", "ingrid"], ["paint_grid"]))
    # out colours 1..9 = input OR paint ; channel 0 = input ch0 AND NOT any colour
    nodes.append(helper.make_node("Add", ["input", "paint_grid"], ["sum_all"]))  # (1,10,30,30)
    add(np.array([1], np.int64), "c1")
    add(np.array([10], np.int64), "c10")
    add(np.array([1], np.int64), "axc")
    nodes.append(helper.make_node("Slice", ["sum_all", "c1", "c10", "axc"], ["col_part"]))  # (1,9,30,30)
    nodes.append(helper.make_node("ReduceSum", ["col_part"], ["anycol"], axes=[1], keepdims=1))  # (1,1,30,30)
    nodes.append(helper.make_node("Greater", ["anycol", "half"], ["anycol_b"]))
    nodes.append(helper.make_node("Cast", ["anycol_b"], ["anycol_f"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Slice", ["input", "ax0", "c1", "axc"], ["ch0"]))  # (1,1,30,30)
    nodes.append(helper.make_node("Sub", ["onef", "anycol_f"], ["noany"]))
    nodes.append(helper.make_node("Mul", ["ch0", "noany"], ["ch0_keep"]))
    nodes.append(helper.make_node("Greater", ["col_part", "half"], ["col_b"]))  # (1,9,30,30) bool
    nodes.append(helper.make_node("Greater", ["ch0_keep", "half"], ["ch0_b"]))  # (1,1,30,30) bool
    nodes.append(helper.make_node("Concat", ["ch0_b", "col_b"], ["output"], axis=1))  # (1,10,30,30) bool

    graph = helper.make_graph(
        nodes, "t080_motif_stamp",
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
