#!/usr/bin/env python3
"""Task 003 minimal rebuild: vertical-period extension 6->9 rows, color 1->2.

Rule (verified 265/265 in numpy): inputs are 6x3, colors {0,1}; output is 9x3,
colors {0,2}. The input rows have a smallest vertical period p in {2,3,4}
(out[r]=in[r mod p]). Output = first 6 rows copied (= in[0:6]) plus 3 appended
rows that continue the period. Concretely on the on-mask M (6x3):
  is2 = (M[2:6]==M[0:4]),  is3 = (M[3:6]==M[0:3]),  is4 = (M[4:6]==M[0:2])
  c2=is2, c3=is3, c4=is4*(1-is2)   (mutually exclusive, exactly one is 1)
  row6 = (c2+c3)*M[0] + c4*M[2]
  row7 = (c2+c3)*M[1] + c4*M[3]
  row8 = (c2+c4)*M[0] + c3*M[2]
Color recolor 1->2 handled by emitting channel 2 for on cells.

Graph (opset 12, ~40 nodes, all intermediates <=9x3): slice the channel-1 on
-mask M (6x3) from the input and cast to fp16. Detect period via three
ReduceSumSquare(Sub(slice_a, slice_b)) == 0 flags, build the 9x3 on-mask O =
Concat(M, top, bot), then Equal(O_4d, rng=[0.,-1.,1.]) gives a (1,3,9,3) bool:
channel 0 fires where O==0 (grid bg), channel 2 where O==1 (on cell), the dummy
channel 1 (rng=-1) never fires. Cast to uint8, then Pad to (1,10,30,30) (+7 zero
channels, rows->30, cols->30) so all padded/outside cells are 0 (<=0). Output
dtype uint8 (output tensor is free); harness thresholds >0. Cost mem+params=711.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task003.onnx"
TASK = 3


def build():
    init = [
        # slice params: channel 1, rows 0:6, cols 0:3 from input (1,10,30,30)
        numpy_helper.from_array(np.array([0, 1, 0, 0], np.int64), "in_starts"),
        numpy_helper.from_array(np.array([1, 2, 6, 3], np.int64), "in_ends"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "in_axes"),
        # row-slice helpers on M (6,3) axis 0
        numpy_helper.from_array(np.array([0], np.int64), "a0"),
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(np.array([4], np.int64), "i4"),
        numpy_helper.from_array(np.array([6], np.int64), "i6"),
        numpy_helper.from_array(np.array([3], np.int64), "i3"),
        numpy_helper.from_array(np.array([5], np.int64), "i5"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array(0.0, np.float16), "zero"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one"),
        # pad (1,3,9,3) uint8 -> (1,10,30,30): +7 channels, rows 21, cols 27
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 7, 21, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "zeropad"),
        # per-channel match value: ch0 matches off (0.0), ch2 matches on (1.0),
        # ch1 matches the impossible value -1.0
        numpy_helper.from_array(
            np.array([0., -1., 1.], np.float16).reshape(1, 3, 1, 1), "rng"),
    ]
    nodes = [
        # M = on-mask (6,3) float
        helper.make_node("Slice", ["input", "in_starts", "in_ends", "in_axes"],
                         ["Msl"]),
        helper.make_node("Cast", ["Msl"], ["Mc"], to=TensorProto.FLOAT16),
        helper.make_node("Squeeze", ["Mc"], ["M"], axes=[0, 1]),  # (6,3) fp16

        # period diffs
        # s_a = M[0:4], s_b = M[2:6] ; is2
        helper.make_node("Slice", ["M", "i0", "i4", "a0"], ["m04"]),
        helper.make_node("Slice", ["M", "i2", "i6", "a0"], ["m26"]),
        helper.make_node("Sub", ["m04", "m26"], ["d2v"]),
        helper.make_node("ReduceSumSquare", ["d2v"], ["d2"], keepdims=0),
        helper.make_node("Equal", ["d2", "zero"], ["is2b"]),
        helper.make_node("Cast", ["is2b"], ["c2"], to=TensorProto.FLOAT16),
        # is3: M[0:3] vs M[3:6]
        helper.make_node("Slice", ["M", "i0", "i3", "a0"], ["m03"]),
        helper.make_node("Slice", ["M", "i3", "i6", "a0"], ["m36"]),
        helper.make_node("Sub", ["m03", "m36"], ["d3v"]),
        helper.make_node("ReduceSumSquare", ["d3v"], ["d3"], keepdims=0),
        helper.make_node("Equal", ["d3", "zero"], ["is3b"]),
        helper.make_node("Cast", ["is3b"], ["c3"], to=TensorProto.FLOAT16),
        # is4: M[0:2] vs M[4:6]
        helper.make_node("Slice", ["M", "i0", "i2", "a0"], ["m02"]),
        helper.make_node("Slice", ["M", "i4", "i6", "a0"], ["m46"]),
        helper.make_node("Sub", ["m02", "m46"], ["d4v"]),
        helper.make_node("ReduceSumSquare", ["d4v"], ["d4"], keepdims=0),
        helper.make_node("Equal", ["d4", "zero"], ["is4b"]),
        helper.make_node("Cast", ["is4b"], ["is4"], to=TensorProto.FLOAT16),
        # c4 = is4 * (1 - c2)
        helper.make_node("Sub", ["one", "c2"], ["not2"]),
        helper.make_node("Mul", ["is4", "not2"], ["c4"]),

        # row blocks needed (reuse m02 = M[0:2] from is4 computation)
        helper.make_node("Slice", ["M", "i2", "i4", "a0"], ["M23"]),   # rows2,3
        helper.make_node("Slice", ["M", "i0", "i1", "a0"], ["M0"]),    # row0
        helper.make_node("Slice", ["M", "i2", "i3", "a0"], ["M2"]),    # row2

        # c2+c3 and c2+c4 scalars
        helper.make_node("Add", ["c2", "c3"], ["c23"]),
        helper.make_node("Add", ["c2", "c4"], ["c24"]),

        # top = (c2+c3)*M01 + c4*M23   (rows 6,7)
        helper.make_node("Mul", ["m02", "c23"], ["t1"]),
        helper.make_node("Mul", ["M23", "c4"], ["t2"]),
        helper.make_node("Add", ["t1", "t2"], ["top"]),
        # bot = (c2+c4)*M0 + c3*M2     (row 8)
        helper.make_node("Mul", ["M0", "c24"], ["b1"]),
        helper.make_node("Mul", ["M2", "c3"], ["b2"]),
        helper.make_node("Add", ["b1", "b2"], ["bot"]),

        # O = concat(M, top, bot) -> (9,3)
        helper.make_node("Concat", ["M", "top", "bot"], ["O"], axis=0),

        # O (9,3) float 0/1 -> unsqueeze to (1,1,9,3)
        helper.make_node("Unsqueeze", ["O"], ["Omap4"], axes=[0, 1]),
        # Equal vs per-channel match value -> (1,10,9,3) bool
        helper.make_node("Equal", ["Omap4", "rng"], ["Obool"]),
        helper.make_node("Cast", ["Obool"], ["Obig"], to=TensorProto.UINT8),
        # pad to (1,10,30,30) with 0 (pad region all <=0) -> output (uint8)
        helper.make_node("Pad", ["Obig", "pads", "zeropad"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t003_period",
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
