#!/usr/bin/env python
"""Task 208 minimal rebuild: copy a hollow box to the matching empty hole.

Rule (verified 266/266 over train+test+arc-gen):
  The 21x21 input contains exactly ONE hollow rectangle drawn in a special
  color `sc` (border = `sc`, interior all color-0). `sc` appears ONLY as that
  box (count == perimeter). Somewhere else is a UNIQUE all-0 rectangle of the
  SAME interior size. Output = input with the box border (`sc`) also drawn
  around that empty hole.

Per candidate box size (bh,bw) in 4..7 x 4..7 (ih=bh-2, iw=bw-2,
peri = bh*bw - ih*iw):
  Z          = color-0 plane                                  (1,1,30,30)
  zero_rect  = Conv(Z, ones(ih,iw)) == ih*iw          empty-interior topleft
  core       = ConvTranspose(zero_rect, ones(ih,iw)) > 0      filled interiors
  ring_s     = (MaxPool3x3(core) > 0) AND NOT core            1-px borders
  gate_{c,s} = count(c)==peri AND nrows(c)==bh AND ncols(c)==bw
               (color c is a hollow box of exactly size bh x bw)
  gate_s     = OR_c gate_{c,s} ;  colorvec_c = OR_s gate_{c,s}
  ring_total = OR_s (gate_s AND ring_s)
  output_c   = (x_c AND NOT ring_total) OR (colorvec_c AND ring_total)

Exactly one (c,s) is ever valid. Bounding-box gate (row/col projections) is
used instead of a spatial ring-conv to keep intermediates tiny. Conv/pool work
in fp16; masks are bool. Output is BOOL (free).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task208.onnx"
TASK = 208
SIZES = [(h, w) for h in range(4, 8) for w in range(4, 8)]
F16 = TensorProto.FLOAT16


def build():
    init = []
    nodes = []
    names = set()

    def add_init(arr, name):
        if name not in names:
            init.append(numpy_helper.from_array(arr, name))
            names.add(name)
        return name

    add_init(np.array(0.0, np.float16), "h0")
    add_init(np.array(0.0, np.float32), "f0")

    # Z = color-0 plane restricted to the 22x22 top-left window (grid is 21x21),
    # cast to fp16 for the conv pipeline.
    add_init(np.array([0, 0, 0], np.int64), "zs_start")
    add_init(np.array([1, 22, 22], np.int64), "zs_end")
    add_init(np.array([1, 2, 3], np.int64), "zs_axes")
    nodes.append(helper.make_node("Slice", ["input", "zs_start", "zs_end",
                                            "zs_axes"], ["Z32"]))
    nodes.append(helper.make_node("Cast", ["Z32"], ["Z"], to=F16))

    # projections for bbox gate (fp32, directly on input)
    nodes.append(helper.make_node("ReduceSum", ["input"], ["cnt"],
                                  axes=[2, 3], keepdims=1))
    nodes.append(helper.make_node("ReduceMax", ["input"], ["rowhas"],
                                  axes=[3], keepdims=1))
    nodes.append(helper.make_node("ReduceSum", ["rowhas"], ["nrows"],
                                  axes=[2], keepdims=1))
    nodes.append(helper.make_node("ReduceMax", ["input"], ["colhas"],
                                  axes=[2], keepdims=1))
    nodes.append(helper.make_node("ReduceSum", ["colhas"], ["ncols"],
                                  axes=[3], keepdims=1))

    ring_total_terms = []
    colorvec_terms = []

    for (bh, bw) in SIZES:
        ih, iw = bh - 2, bw - 2
        peri = bh * bw - ih * iw
        tag = f"s{bh}{bw}"

        wname = f"ones_{ih}_{iw}"
        add_init(np.ones((1, 1, ih, iw), np.float16), wname)
        # ring ConvTranspose kernel (1,1,bh,bw): border=1, interior=0
        rk = np.ones((1, 1, bh, bw), np.float16)
        rk[0, 0, 1:-1, 1:-1] = 0.0
        rkname = f"ringk_{tag}"
        add_init(rk, rkname)

        # zero_rect = Equal(Conv(Z, ones), ih*iw)  -> bool
        zrc = f"zrc_{tag}"
        nodes.append(helper.make_node("Conv", ["Z", wname], [zrc],
                                      kernel_shape=[ih, iw]))
        thr = f"thr_{ih*iw}"
        add_init(np.array(float(ih * iw), np.float16), thr)
        zr_b = f"zrb_{tag}"
        nodes.append(helper.make_node("Equal", [zrc, thr], [zr_b]))

        # bbox gate: cnt==peri AND nrows==bh AND ncols==bw  -> (1,10,1,1) bool
        perit = f"p_{peri}"
        add_init(np.array(float(peri), np.float32), perit)
        bht = f"bh_{bh}"
        add_init(np.array(float(bh), np.float32), bht)
        bwt = f"bw_{bw}"
        add_init(np.array(float(bw), np.float32), bwt)
        g1 = f"g1_{tag}"
        nodes.append(helper.make_node("Equal", ["cnt", perit], [g1]))
        g2 = f"g2_{tag}"
        nodes.append(helper.make_node("Equal", ["nrows", bht], [g2]))
        g3 = f"g3_{tag}"
        nodes.append(helper.make_node("Equal", ["ncols", bwt], [g3]))
        g12 = f"g12_{tag}"
        nodes.append(helper.make_node("And", [g1, g2], [g12]))
        gate_cs = f"gatecs_{tag}"   # (1,10,1,1) bool
        nodes.append(helper.make_node("And", [g12, g3], [gate_cs]))
        colorvec_terms.append(gate_cs)

        # gate_s = OR over channels -> (1,1,1,1) fp16 (0 or 1)
        gate_cs_f = f"gcsf_{tag}"
        nodes.append(helper.make_node("Cast", [gate_cs], [gate_cs_f], to=F16))
        gate_s_f = f"gsf_{tag}"
        nodes.append(helper.make_node("ReduceMax", [gate_cs_f], [gate_s_f],
                                      axes=[1], keepdims=1))

        # gated zero_rect (fp16): gate_s where interior found, else 0.
        # non-winning sizes contribute nothing.
        zr_g = f"zrg_{tag}"
        nodes.append(helper.make_node("Where", [zr_b, gate_s_f, "h0"], [zr_g]))

        # spread each gated interior topleft into a box-ring via ConvTranspose.
        # The box lands one row/col late; crop 1 from begin via pads -> 22x22.
        rt = f"rt_{tag}"
        nodes.append(helper.make_node("ConvTranspose", [zr_g, rkname], [rt],
                                      kernel_shape=[bh, bw], pads=[1, 1, 1, 1]))
        ring_total_terms.append(rt)

    # sum fp16 ring contributions (only the winning size is nonzero)
    nodes.append(helper.make_node("Sum", ring_total_terms, ["ringsum"]))
    ring24 = "ring24"
    nodes.append(helper.make_node("Greater", ["ringsum", "h0"], [ring24]))
    colorvec = _or_chain(nodes, colorvec_terms, "colorvec")

    # pad ring_total from 24x24 to 30x30 (zeros outside grid)
    add_init(np.array(0, np.uint8), "u8z")
    add_init(np.array([0, 0, 0, 0, 0, 0, 8, 8], np.int64), "pad6")
    nodes.append(helper.make_node("Cast", [ring24], ["rt_u8"],
                                  to=TensorProto.UINT8))
    nodes.append(helper.make_node("Pad", ["rt_u8", "pad6", "u8z"], ["rt_pad"]))
    nodes.append(helper.make_node("Cast", ["rt_pad"], ["ring_total"],
                                  to=TensorProto.BOOL))

    # output_c = ring ? colorvec_c : (input_c > 0)   (uint8 Where, then >0)
    add_init(np.array(0, np.uint8), "u8zero")
    nodes.append(helper.make_node("Cast", ["input"], ["xb_u8"],
                                  to=TensorProto.UINT8))
    nodes.append(helper.make_node("Cast", [colorvec], ["cv_u8"],
                                  to=TensorProto.UINT8))
    nodes.append(helper.make_node("Where", ["ring_total", "cv_u8", "xb_u8"],
                                  ["merged"]))
    nodes.append(helper.make_node("Greater", ["merged", "u8zero"], ["output"]))

    graph = helper.make_graph(
        nodes, "t208_boxcopy",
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


def _or_chain(nodes, terms, prefix):
    cur = terms[0]
    for k, t in enumerate(terms[1:]):
        nxt = f"{prefix}_{k}"
        nodes.append(helper.make_node("Or", [cur, t], [nxt]))
        cur = nxt
    return cur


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
