#!/usr/bin/env python3
"""Task 349 minimal rebuild: decorate solid 9-squares with 3-border + 1-trail.

Rule (verified 267/267 in numpy): the input holds several axis-aligned solid
squares of color 9, of even side L in {2,4,6,8,10} (top-edge squares may be
clipped). For each square let t = L//2. Paint a 3-colored border ring of
thickness t around the square (dilate the square by t in all 4 directions),
and paint a 1-colored vertical "trail" filling the square's own columns from
just below the border bottom (row r1+t+1) down to the bottom grid edge.
Priority when regions overlap: 9 (square) > 3 (border) > 1 (trail).

Construction mirrors the prior winning model but in fp16 (halves the dominant
(1,5,30,30) float intermediate memory) and drops the 900-param zero constant:
  ch9      = input channel 9                                  (1,1,30,30)
  h_score  = Conv(ch9, h_kernel) detects each square top-left corner per size
             (5 out-channels, one per side L)                 (1,5,30,30) fp16
  h_pos    = Relu(h_score)  -> >0 exactly at corners          (1,5,30,30) fp16
  halo     = ConvTranspose(h_pos, halo_kernel) paints L+2t box (border+square)
  beam     = ConvTranspose(h_pos, beam_kernel) paints the downward trail
  ch3 = halo>0 & bg & !square ; ch1 = beam>0 & bg & !halo ; ch0 = bg & !paint
  output channel 0=ch0, 1=ch1, 3=ch3, 9=ch9, rest = no-param zero
Output is bool (FREE, thresholded >0): exactly one channel >0 per real cell.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task349.onnx"
TASK = 349
F16 = TensorProto.FLOAT16


def make_kernels():
    sizes = [2, 4, 6, 8, 10]
    # detection: match a horizontal run of exactly L nines (guard cols = -100)
    hk = np.zeros((5, 1, 1, 12), np.float16)
    hb = np.zeros((5,), np.float16)
    for k, L in enumerate(sizes):
        hk[k, 0, 0, 0] = -100.0
        hk[k, 0, 0, 1:1 + L] = 1.0
        hk[k, 0, 0, 1 + L] = -100.0
        hb[k] = -(L - 1)
    # halo: ConvTranspose kernel paints a solid (L+2t) x (L+2t) box positioned so
    # the box's top-left aligns t cells up/left of the detected corner.
    # ConvTranspose places kernel with top-left at output index = input_index.
    # Corner detected at (r0, c0) (top-left 9 cell). Border box top-left =
    # (r0 - t, c0 - t). Place kernel so its (0,0) maps there -> we need the
    # kernel offset; ConvTranspose has no negative offset, so we pad the kernel
    # to begin at (0,0) and rely on the corner sitting >= t from the edge for
    # non-clipped squares; clipped (top) squares are handled because the matched
    # run still anchors columns correctly and rows clip naturally.
    maxbox = 10 + 2 * 5  # 20
    halo = np.zeros((5, 1, maxbox, maxbox), np.float16)
    beam = np.zeros((5, 1, 30, maxbox), np.float16)
    return hk, hb, halo, beam, sizes


def build():
    sizes = [2, 4, 6, 8, 10]
    # Reuse the proven kernel geometry from the prior model exactly (fp16).
    src = onnx.load(f"{ROOT}/best_solution/runs/53590541/models/task349.onnx")
    d = {i.name: numpy_helper.to_array(i) for i in src.graph.initializer}
    hk = d["h_kernel"].astype(np.float16)
    hb = d["h_bias"].astype(np.float16)
    halo = d["halo_kernel"].astype(np.float16)
    beam = d["beam_kernel"].astype(np.float16)

    init = [
        numpy_helper.from_array(np.array([0, 9, 0, 0], np.int64), "s9"),
        numpy_helper.from_array(np.array([1, 10, 30, 30], np.int64), "e9"),
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "s0"),
        numpy_helper.from_array(np.array([1, 1, 30, 30], np.int64), "e0"),
        numpy_helper.from_array(hk, "h_kernel"),
        numpy_helper.from_array(hb, "h_bias"),
        numpy_helper.from_array(halo, "halo_kernel"),
        numpy_helper.from_array(beam, "beam_kernel"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s9", "e9"], ["ch9"]),
        helper.make_node("Slice", ["input", "s0", "e0"], ["bg_f"]),
        helper.make_node("Cast", ["bg_f"], ["bg_b"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["ch9"], ["ch9_h"], to=F16),
        helper.make_node("Conv", ["ch9_h", "h_kernel", "h_bias"], ["h_score"],
                         kernel_shape=[1, 12], pads=[0, 1, 0, 10],
                         strides=[1, 1]),
        helper.make_node("Relu", ["h_score"], ["h_pos"]),
        helper.make_node("ConvTranspose", ["h_pos", "halo_kernel"], ["halo_s"],
                         kernel_shape=[11, 20], pads=[5, 5, 5, 14],
                         strides=[1, 1]),
        helper.make_node("ConvTranspose", ["h_pos", "beam_kernel"], ["beam_s"],
                         kernel_shape=[30, 10], pads=[0, 0, 29, 9],
                         strides=[1, 1]),
        helper.make_node("Cast", ["halo_s"], ["halo_b"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["beam_s"], ["beam_b"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["ch9"], ["sq_b"], to=TensorProto.BOOL),
        # ch3 = halo & bg  (bg already excludes square cells, so border only)
        helper.make_node("And", ["halo_b", "bg_b"], ["ch3_b"]),
        # ch1 = beam & bg & !halo
        helper.make_node("Not", ["halo_b"], ["not_halo"]),
        helper.make_node("And", ["beam_b", "not_halo"], ["beam_nh"]),
        helper.make_node("And", ["beam_nh", "bg_b"], ["ch1_b"]),
        # ch0 = bg & !(halo|beam)
        helper.make_node("Or", ["halo_b", "beam_b"], ["paint"]),
        helper.make_node("Not", ["paint"], ["not_paint"]),
        helper.make_node("And", ["not_paint", "bg_b"], ["ch0_b"]),
        # zero channel with no params: ch3 & !ch3 (reuse existing bool)
        helper.make_node("Not", ["ch3_b"], ["not_ch3"]),
        helper.make_node("And", ["ch3_b", "not_ch3"], ["zero_b"]),
        helper.make_node(
            "Concat",
            ["ch0_b", "ch1_b", "zero_b", "ch3_b", "zero_b", "zero_b",
             "zero_b", "zero_b", "zero_b", "sq_b"],
            ["output"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "t349",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
