#!/usr/bin/env python3
"""Task 280 minimal rebuild: beam shot from a 2 on a bar's short end.

Rule (verified 267/267 in numpy): the grid (10x10 or 20x20) holds two solid
rectangular bars of 3s; each bar has exactly one 2 on its SHORT end. From that 2
a beam shoots OUTWARD (away from the bar) straight to the grid border. The beam's
center line (the 2's row/col continued) is colored 2; the body flanking it is
colored 3, total beam width = 2*depth-1 with depth = bar thickness (short-end
length). Beams never disagree on overlap; bar cells and the input are preserved;
everything outside the true grid stays 0 (grid size detected: 20x20 iff any input
cell is present at row>=10 or col>=10, else 10x10).

Direction at a 2 is local: outward neighbor empty, opposite neighbor present.
depth>=o+1 at the 2 iff the bar is present at opposite steps 0..o. Centerline =
the 2 flooded outward to the border. Body at perpendicular offset o exists where
depth>=o+1 (perp-dilate the depth-gated centerline by o).

The whole graph runs on a 20x20 bool/uint8 crop (all grids <=20x20) and emits a
bool (1,10,30,30): ch0 fires on inside-grid background, ch2 on 2-cells, ch3 on
3-cells; channels 1,4..9 never fire (inputs only contain colors 0/2/3).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task280.onnx"
TASK = 280
N = 20
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # U, D, L, R


class G:
    def __init__(self):
        self.nodes = []
        self.init = []
        self._seen = set()
        self._uid = 0

    def k(self, name, arr):
        """Add a named initializer once."""
        if name not in self._seen:
            self.init.append(numpy_helper.from_array(np.asarray(arr), name))
            self._seen.add(name)
        return name

    def n(self, op, ins, out, **attrs):
        self.nodes.append(helper.make_node(op, ins, [out], **attrs))
        return out

    def tmp(self, base):
        self._uid += 1
        return f"{base}_{self._uid}"

    # --- helpers --------------------------------------------------------
    def shift(self, src, dy, dx, tag):
        """Shift a (1,1,N,N) bool tensor: out[r,c]=src[r-dy,c-dx], False-fill."""
        if dy == 0 and dx == 0:
            return src
        pt, pb = max(dy, 0), max(-dy, 0)
        pl, pr = max(dx, 0), max(-dx, 0)
        pads = self.k(f"pads_{pt}_{pl}_{pb}_{pr}",
                      np.array([0, 0, pt, pl, 0, 0, pb, pr], np.int64))
        p = self.n("Pad", [src, pads, "false_b"], self.tmp(tag + "p"),
                   mode="constant")
        sr, sc = pb, pr
        st = self.k(f"st_{sr}_{sc}", np.array([sr, sc], np.int64))
        en = self.k(f"en_{sr}_{sc}", np.array([sr + N, sc + N], np.int64))
        return self.n("Slice", [p, st, en, "ax23"], self.tmp(tag + "s"))

    def flood(self, src, dy, dx, tag):
        """Flood bool src outward in (dy,dx) to border via CumSum>0."""
        axis = 2 if dy != 0 else 3
        rev = 1 if (dy < 0 or dx < 0) else 0
        ci = self.n("Cast", [src], self.tmp(tag + "ci"), to=TensorProto.INT32)
        axn = self.k(f"axc{axis}", np.array(axis, np.int64))
        cs = self.n("CumSum", [ci, axn], self.tmp(tag + "cs"), reverse=rev)
        return self.n("Greater", [cs, "i0"], self.tmp(tag + "fl"))


def build():
    g = G()
    g.k("false_b", np.array(False))
    g.k("ax23", np.array([2, 3], np.int64))
    g.k("ax1", np.array([1], np.int64))
    g.k("z2", np.array([0, 0], np.int64))
    g.k("n2", np.array([N, N], np.int64))
    g.k("f0", np.array(0.0, np.float32))
    g.k("i0", np.array(0, np.int32))
    g.k("c2", np.array([2], np.int64))
    g.k("c3", np.array([3], np.int64))
    g.k("c4", np.array([4], np.int64))

    # present P and T2(==2), cropped to NxN bool
    g.k("rax1", np.array([1], np.int64))
    g.n("ReduceSum", ["input", "rax1"], "psum", keepdims=1)
    g.n("Slice", ["psum", "z2", "n2", "ax23"], "pcrop")
    g.n("Greater", ["pcrop", "f0"], "P")
    g.n("Slice", ["input", "c2", "c3", "ax1"], "t2c")
    g.n("Slice", ["t2c", "z2", "n2", "ax23"], "t2crop")
    g.n("Greater", ["t2crop", "f0"], "T2")
    g.n("Slice", ["input", "c3", "c4", "ax1"], "i3c")
    g.n("Slice", ["i3c", "z2", "n2", "ax23"], "i3crop")
    g.n("Greater", ["i3crop", "f0"], "I3")

    # grid mask gm: is20 iff present at row>=10 or col>=10
    g.k("st_lo", np.array([10, 0], np.int64))
    g.n("Slice", ["pcrop", "st_lo", "n2", "ax23"], "plo")
    g.n("ReduceMax", ["plo"], "is20f", axes=[2, 3], keepdims=1)
    g.n("Greater", ["is20f", "f0"], "is20")
    lt10 = np.zeros((1, 1, N, N), bool)
    lt10[:, :, :10, :10] = True
    g.k("lt10", lt10)
    # gm = lt10 | is20  (when is20 true -> all cells true = 20x20 grid)
    g.n("Or", ["lt10", "is20"], "gm")

    # paintok = ~P | T2
    g.n("Not", ["P"], "notP")
    g.n("Or", ["notP", "T2"], "paintok")

    out2_parts, out3_parts = [], []
    for di, (dy, dx) in enumerate(DIRS):
        tg = f"d{di}"
        outN = g.shift("P", -dy, -dx, tg + "oN")
        oppN = g.shift("P", dy, dx, tg + "pN")
        g.n("Not", [outN], tg + "noN")
        g.n("And", ["T2", tg + "noN"], tg + "a1")
        src = g.n("And", [tg + "a1", oppN], tg + "src")

        cfl = g.flood(src, dy, dx, tg + "c")
        c = g.n("And", [cfl, "paintok"], tg + "C")
        out2_parts.append(c)

        py, px = dx, dy
        body = c
        acc = "P"
        for o in range(1, 6):
            shp = g.shift("P", o * dy, o * dx, f"{tg}as{o}")
            acc = g.n("And", [acc, shp], f"{tg}acc{o}")
            to = g.n("And", [src, acc], f"{tg}to{o}")
            tofl = g.flood(to, dy, dx, f"{tg}tf{o}")
            ct = g.n("And", [tofl, c], f"{tg}ct{o}")
            cti = g.n("Cast", [ct], f"{tg}cti{o}", to=TensorProto.UINT8)
            if py == 0:
                ks, pads = [1, 2 * o + 1], [0, o, 0, o]
            else:
                ks, pads = [2 * o + 1, 1], [o, 0, o, 0]
            dil = g.n("MaxPool", [cti], f"{tg}dil{o}",
                      kernel_shape=ks, pads=pads, strides=[1, 1])
            dilb = g.n("Cast", [dil], f"{tg}dilb{o}", to=TensorProto.BOOL)
            body = g.n("Or", [body, dilb], f"{tg}body{o}")
        bodyok = g.n("And", [body, "paintok"], f"{tg}bok")
        out3_parts.append(bodyok)

    def ortree(parts, name):
        cur = parts[0]
        for i, p in enumerate(parts[1:]):
            cur = g.n("Or", [cur, p], f"{name}{i}")
        return cur

    out2 = ortree(out2_parts, "O2")
    out3 = ortree(out3_parts + ["I3"], "O3")
    # 2 takes priority over 3
    g.n("Not", [out2], "no2")
    g.n("And", [out3, "no2"], "out3p")
    o2m = g.n("And", [out2, "gm"], "o2m")
    o3m = g.n("And", ["out3p", "gm"], "o3m")
    g.n("Or", [o2m, o3m], "fg")
    g.n("Not", ["fg"], "notfg")
    bg = g.n("And", ["notfg", "gm"], "bg")

    g.k("fplane", np.zeros((1, 1, N, N), bool))
    chans = [bg, "fplane", o2m, o3m] + ["fplane"] * 6
    g.n("Concat", chans, "cat20", axis=1)
    g.k("padout", np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64))
    g.n("Pad", ["cat20", "padout", "false_b"], "output", mode="constant")

    graph = helper.make_graph(
        g.nodes, "t280_beam",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=g.init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
