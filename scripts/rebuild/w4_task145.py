#!/usr/bin/env python3
"""Task 145 minimal rebuild: largest/smallest enclosed rectangle fill.

Rule (verified 267/267 in numpy): input has only colors 0 and 2; the 2s
partition the grid into solid 0-rectangles. The connected 0-region(s) of
maximum area become color 1, the region(s) of minimum area become color 8,
all other 0-cells stay 0, and the 2s stay 2 (ties -> every region of that
extreme area is colored).

Area without connected-component labeling: every region is a solid rectangle,
so region area = (full vertical 0-run through cell) * (full horizontal 0-run).
With 1-based indices idx=1..G along an axis and barriers = (2-cell or pad):
  prev = forward  inclusive prefix-max of (barrier ? idx : 0)   (0 if none)
  nxt  = G+1 - (backward inclusive prefix-max of (barrier ? G+1-idx : 0))
  full_run = nxt - prev - 1
(no boundary clamp needed: pad cells beyond the grid are 0-channel-off, i.e.
barriers, and a run flush to the grid edge correctly gets nxt = G+1). Each
prefix-max is a 5-step Hillis-Steele doubling (shifts 1,2,4,8,16; G=20 cap)
done with uint8 Concat shifts + uint8 Max. The two per-axis run values are
combined in float16; area = vrun * hrun. Output channels via one broadcast
Equal of a padded fp32 code map against per-channel color codes (output FREE):
ch1=max region, ch8=min region, ch0=other zero-cell, ch2=2-cell, else never.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task145.onnx"
TASK = 145
G = 20
F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8
SH = [1, 2, 4, 8, 16]


def build():
    init, nodes = [], []

    def ai(arr, name):
        init.append(numpy_helper.from_array(arr, name))
        return name

    ai(np.array([0, 0, 0], np.int64), "c0s")
    ai(np.array([1, G, G], np.int64), "c0e")
    ai(np.array([2, 0, 0], np.int64), "c2s")
    ai(np.array([3, G, G], np.int64), "c2e")
    ai(np.array([1, 2, 3], np.int64), "cax")
    ai(np.array([0, 0, 0, 0, 0, 0, 10, 10], np.int64), "padG")
    ai(np.array(np.float32(-1.0), np.float32), "fm1")
    ai(np.array([0, 1, 2, -2, -2, -2, -2, -2, 8, -2], np.float32).reshape(1, 10, 1, 1),
       "codes")
    # fp16 scalars
    ai(np.array(np.float16(0.0), np.float16), "zero")
    ai(np.array(np.float16(1.0), np.float16), "one")
    ai(np.array(np.float16(8.0), np.float16), "h8")
    ai(np.array(np.float16(2.0), np.float16), "h2")
    ai(np.array(np.float16(-1.0), np.float16), "hm1")
    ai(np.array(np.float16(20.0), np.float16), "h20")
    ai(np.array(np.float16(2000.0), np.float16), "big")
    # uint8 const 0
    ai(np.array(0, np.uint8), "u0")
    # 1-based index ramps (uint8) for rows / cols, broadcast over (1,1,G,G)
    idxR = np.arange(1, G + 1, dtype=np.uint8).reshape(1, 1, G, 1)
    idxC = np.arange(1, G + 1, dtype=np.uint8).reshape(1, 1, 1, G)
    ai(np.broadcast_to(idxR, (1, 1, G, G)).copy(), "idxR")      # row index
    ai(np.broadcast_to(idxC, (1, 1, G, G)).copy(), "idxC")      # col index
    ai(np.broadcast_to((G + 1 - idxR).astype(np.uint8), (1, 1, G, G)).copy(), "ridxR")
    ai(np.broadcast_to((G + 1 - idxC).astype(np.uint8), (1, 1, G, G)).copy(), "ridxC")
    # uint8 zero blocks for Concat shifts (per k, per axis)
    for k in SH:
        ai(np.zeros((1, 1, k, G), np.uint8), f"zR{k}")   # rows
        ai(np.zeros((1, 1, G, k), np.uint8), f"zC{k}")   # cols
        ai(np.array([0], np.int64), f"s0_{k}")
        ai(np.array([G - k], np.int64), f"eK_{k}")       # keep first G-k
        ai(np.array([k], np.int64), f"sK_{k}")           # start at k
        ai(np.array([G], np.int64), f"eG_{k}")

    # ---- crop masks (top-left GxG) ----
    nodes.append(helper.make_node("Slice", ["input", "c0s", "c0e", "cax"], ["Z32"]))
    nodes.append(helper.make_node("Cast", ["Z32"], ["Zb"], to=TensorProto.BOOL))  # True=0-cell
    nodes.append(helper.make_node("Not", ["Zb"], ["bar"]))                        # barrier (2/pad)
    nodes.append(helper.make_node("Slice", ["input", "c2s", "c2e", "cax"], ["c2_32"]))
    nodes.append(helper.make_node("Cast", ["c2_32"], ["c2b"], to=TensorProto.BOOL))

    def pmax(src, axis, fwd, tag):
        """uint8 inclusive prefix-max via Concat shifts (fill 0) + Max."""
        cur = src
        for k in SH:
            sh = f"{tag}_sh{k}"
            if fwd:   # shift toward higher index: keep first G-k, prepend zeros
                sl = f"{tag}_sl{k}"
                nodes.append(helper.make_node(
                    "Slice", [cur, f"s0_{k}", f"eK_{k}", _axc(axis)], [sl]))
                z = f"zR{k}" if axis == 2 else f"zC{k}"
                nodes.append(helper.make_node("Concat", [z, sl], [sh], axis=axis))
            else:     # shift toward lower index: drop first k, append zeros
                sl = f"{tag}_sl{k}"
                nodes.append(helper.make_node(
                    "Slice", [cur, f"sK_{k}", f"eG_{k}", _axc(axis)], [sl]))
                z = f"zR{k}" if axis == 2 else f"zC{k}"
                nodes.append(helper.make_node("Concat", [sl, z], [sh], axis=axis))
            m = f"{tag}_m{k}"
            nodes.append(helper.make_node("Max", [cur, sh], [m]))
            cur = m
        return cur

    _axc_cache = {}

    def _axc(axis):
        if axis not in _axc_cache:
            nm = f"axc{axis}"
            ai(np.array([axis], np.int64), nm)
            _axc_cache[axis] = nm
        return _axc_cache[axis]

    def fullrun(axis, tag):
        ridx = "idxR" if axis == 2 else "idxC"
        rridx = "ridxR" if axis == 2 else "ridxC"
        nodes.append(helper.make_node("Where", ["bar", ridx, "u0"], [f"{tag}_bP"]))
        prev8 = pmax(f"{tag}_bP", axis, True, tag + "P")          # uint8
        nodes.append(helper.make_node("Where", ["bar", rridx, "u0"], [f"{tag}_bN"]))
        tmx8 = pmax(f"{tag}_bN", axis, False, tag + "N")          # uint8 = max(G+1-idx)
        # combine in fp16: run = (G+1 - tmx) - prev - 1 = G - tmx - prev
        nodes.append(helper.make_node("Cast", [prev8], [f"{tag}_pf"], to=F16))
        nodes.append(helper.make_node("Cast", [tmx8], [f"{tag}_tf"], to=F16))
        nodes.append(helper.make_node("Add", [f"{tag}_pf", f"{tag}_tf"], [f"{tag}_pt"]))
        run = f"{tag}_run"
        nodes.append(helper.make_node("Sub", ["h20", f"{tag}_pt"], [run]))  # G - (prev+tmx)
        return run

    vrun = fullrun(2, "v")
    hrun = fullrun(3, "h")
    nodes.append(helper.make_node("Mul", [vrun, hrun], ["area"]))  # 0 at non-0-cells

    nodes.append(helper.make_node("ReduceMax", ["area"], ["gmax"], keepdims=1))
    nodes.append(helper.make_node("Where", ["Zb", "area", "big"], ["apos"]))
    nodes.append(helper.make_node("ReduceMin", ["apos"], ["gmin"], keepdims=1))

    nodes.append(helper.make_node("Less", ["area", "gmax"], ["nb1"]))
    nodes.append(helper.make_node("Greater", ["area", "gmin"], ["nb8"]))
    nodes.append(helper.make_node("Not", ["nb1"], ["is1c"]))
    nodes.append(helper.make_node("Not", ["nb8"], ["is8c"]))

    # code chain (is1c/is8c valid only on 0-cells -> gated by Zb)
    nodes.append(helper.make_node("Where", ["is8c", "h8", "zero"], ["zc"]))
    nodes.append(helper.make_node("Where", ["is1c", "one", "zc"], ["zc2"]))
    nodes.append(helper.make_node("Where", ["c2b", "h2", "hm1"], ["w_two"]))
    nodes.append(helper.make_node("Where", ["Zb", "zc2", "w_two"], ["code"]))
    nodes.append(helper.make_node("Cast", ["code"], ["codef"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Pad", ["codef", "padG", "fm1"], ["code30f"]))
    nodes.append(helper.make_node("Equal", ["code30f", "codes"], ["output"]))

    graph = helper.make_graph(
        nodes, "t145",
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
    print(f"wrong={wrong} mem={mem} params={params} cost={mem+params} "
          f"points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
