#!/usr/bin/env python3
"""Task 079 minimal rebuild: dominant repeated 3x3 stamp.

Rule (verified 266/266 in numpy on train+test+arc-gen): the 14x14 input contains
several isolated 3x3 stamps, each a solid single color. For each color, a 5x5
"isolation" conv (3x3 box of +1 surrounded by a -9 ring) fires (>0) exactly at
the center of every isolated stamp; the count of fired centers per color picks
the dominant color (plain ArgMax = lowest color on ties, which matches all
examples). The output is that color's 3x3 stamp, cropped at the first fired
center (row-then-col argmax) and placed top-left of the 30x30 grid.

This mirrors the prior 53590541 model but golfs memory: it crops the final 3x3
from the already-sliced 9-channel region (v7) instead of re-gathering the full
(1,10,30,30) fp32 input, uses bool/uint8 intermediates for counting, and pads
the channel dim back to 10 (color 0 = background, all zero) at the end.

Graph (opset 12). All inputs 14x14, colors 1-9.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task079.onnx"
TASK = 79


def build():
    # 5x5 isolation detector kernel, shared across all 9 colors (grouped conv).
    k = np.full((5, 5), -9.0, np.float32)
    k[1:4, 1:4] = 1.0
    w = np.broadcast_to(k, (9, 1, 5, 5)).astype(np.float32)

    init = [
        # slice input -> channels 1..10, rows 0..14, cols 0..14
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "sstart"),
        numpy_helper.from_array(np.array([10, 14, 14], np.int64), "send"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "saxes"),
        numpy_helper.from_array(w.astype(np.float16), "wh"),
        numpy_helper.from_array(np.array([0.0], np.float16), "zeroh"),
        numpy_helper.from_array(np.array([1.0], np.float16), "oneh"),
        numpy_helper.from_array(np.array([0, 1, 2], np.int64), "off"),
        # pad: spatial only, to 30x30 (channel 0 added via Concat below)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padzero"),
    ]

    nodes = [
        # v7: (1,9,14,14) f32  -- the only fp32 crop of the input
        helper.make_node("Slice", ["input", "sstart", "send", "saxes"], ["v7"]),
        # v7h: fp16 copy (lets conv + final crop run in fp16 = half memory)
        helper.make_node("Cast", ["v7"], ["v7h"], to=TensorProto.FLOAT16),
        # conv: (1,9,12,12) f16  isolation detector, group=9
        helper.make_node("Conv", ["v7h", "wh"], ["conv"],
                         group=9, kernel_shape=[5, 5], pads=[1, 1, 1, 1]),
        # cf: fp16 (1,9,12,12) 0/1 stamp-center map in one op.
        # conv > 0 only at an isolated stamp center (value = #cells, >=1);
        # Clip to [0,1] gives a clean indicator without a separate bool tensor.
        helper.make_node("Clip", ["conv", "zeroh", "oneh"], ["cf"]),
        # counts: (1,9,1,1) fp16 -> stamps per color
        helper.make_node("ReduceSum", ["cf"], ["counts"],
                         axes=[2, 3], keepdims=1),
        # cdom: (1,1,1,1) int64 dominant color index (0..8)
        helper.make_node("ArgMax", ["counts"], ["cdom"], axis=1, keepdims=1),
        # firedDom: gather dominant color's fired map (fp16) -> (1,1,1,1,12,12)
        helper.make_node("Gather", ["cf", "cdom"], ["firedDomG"], axis=1),
        helper.make_node("Squeeze", ["firedDomG"], ["firedDom"],
                         axes=[1, 2, 3, 4]),  # -> (1,12,12)
        # locate row: ReduceMax over cols -> (1,12) then argmax row
        helper.make_node("ReduceMax", ["firedDom"], ["rowany"],
                         axes=[2], keepdims=0),               # (1,12)
        helper.make_node("ArgMax", ["rowany"], ["r"], axis=1, keepdims=0),  # (1,)
        # gather that row -> (1,1,12) then argmax col
        helper.make_node("Gather", ["firedDom", "r"], ["rowsel"], axis=1),
        helper.make_node("Squeeze", ["rowsel"], ["rowselS"], axes=[1]),  # (1,12)
        helper.make_node("ArgMax", ["rowselS"], ["c"], axis=1, keepdims=0),  # (1,)
        # row/col index vectors: center conv coord -> input crop start = coord
        helper.make_node("Add", ["r", "off"], ["ridx"]),  # (3,)
        helper.make_node("Add", ["c", "off"], ["cidx"]),  # (3,)
        # crop 3 rows then 3 cols from v7h (9-channel fp16 region)
        helper.make_node("Gather", ["v7h", "ridx"], ["cr"], axis=2),  # (1,9,3,14)
        helper.make_node("Gather", ["cr", "cidx"], ["cc"], axis=3),  # (1,9,3,3)
        # background channel 0 = 1 where no color present in the 3x3 stamp window
        helper.make_node("ReduceMax", ["cc"], ["stamp"], axes=[1], keepdims=1),
        helper.make_node("Sub", ["oneh", "stamp"], ["bg"]),  # (1,1,3,3)
        helper.make_node("Concat", ["bg", "cc"], ["full10"], axis=1),  # (1,10,3,3)
        # cast to uint8 while tiny, then pad spatially to the free output
        helper.make_node("Cast", ["full10"], ["ccb"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["ccb", "pads", "padzero"], ["output"],
                         mode="constant"),
    ]

    graph = helper.make_graph(
        nodes, "t079_dominant_stamp",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
