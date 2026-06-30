#!/usr/bin/env python3
"""Task 095 minimal rebuild: 3x3 dilate each color-5 cell with a border of 1s.

Rule (verified 265/265 in numpy on train+test+arc-gen): grids are always 9x9 and
contain only colors 0 and 5. Each cell with color 5 is surrounded by a 3x3 box of
color 1 (the 5 stays; the 8 neighbours become 1 unless they are themselves 5).
Output cell = 5 if input==5; else 1 if any 8-neighbour is 5; else 0.

Let s = is5 mask, n = count of 5s in the 3x3 neighbourhood (including self).
Since the grid is fully populated 9x9, "present" == 1 everywhere, so:
  ch5 = s                       (>0 iff cell is 5)
  ch1 = n - 10*s                (>0 iff n>=1 and s==0 -> border, not a 5)
  ch0 = 1 - n                   (>0 iff n==0 -> background)
  others = 0
All three are linear in {s, n}, where n is a 3x3-ones convolution of s and the
constant 1 is the Conv bias. So a single Conv on just channel 5 (sliced to the
9x9 grid) produces the whole 10-channel 9x9 output; output is thresholded >0 (free).

Graph (opset 12), 2 nodes:
  is5 = Slice(input, [0,5,0,0]:[1,6,9,9])   (1,1,9,9) f32  -> only channel-5 grid
  out = Conv(is5, W[10,1,3,3], B[10], pad=1) (1,10,9,9)     -> output (FREE)
params = 90 (W) + 10 (B) + 8 (slice starts/ends) = 108
memory = (1,1,9,9) f32 slice intermediate = 324 bytes
cost = 432  (vs current single full Conv (10,10,3,3) = 900 params).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task095.onnx"
TASK = 95


def build():
    W = np.zeros((10, 1, 3, 3), dtype=np.float32)
    B = np.zeros((10,), dtype=np.float32)
    # ch5 = s : center weight on is5
    W[5, 0, 1, 1] = 1.0
    # ch1 = n - 10*s : 3x3 ones, center = 1 - 10 = -9
    W[1, 0, :, :] = 1.0
    W[1, 0, 1, 1] = -9.0
    # ch0 = 1 - n : -(3x3 ones) + bias 1
    W[0, 0, :, :] = -1.0
    B[0] = 1.0

    init = [
        numpy_helper.from_array(np.array([0, 5, 0, 0], np.int64), "starts"),
        numpy_helper.from_array(np.array([1, 6, 9, 9], np.int64), "ends"),
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(B, "B"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "starts", "ends"], ["is5"]),
        helper.make_node("Conv", ["is5", "W", "B"], ["output"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1]),
    ]
    graph = helper.make_graph(
        nodes, "t095_dilate5",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 9, 9])],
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


# NOTE (analysis result): the current model is already the minimal valid graph for
# this task: a single Conv input(1,10,30,30) -> output(1,10,30,30) with weight
# (10,10,3,3) = 900 params and ZERO intermediate memory (cost 900).
# It cannot be beaten:
#  * The grader (verify_subset) compares the raw session output against a fixed
#    (1,10,30,30) target with np.array_equal, so the output MUST be (1,10,30,30)
#    (a 9x9 output scores wrong=265).
#  * The pad region (rows/cols >=9) must be all <=0. The only difference between an
#    in-grid background cell and a pad cell is the *present* signal (input ch0/ch5);
#    a Conv bias is global and cannot supply a spatially-bounded "+1", so out-ch0
#    must read input channels 0 AND 5 (out_ch0 = ch0_center - n(ch5)).
#  * Reading >=2 specific input channels via Slice/Gather creates an intermediate
#    of >= (1,k,30,30) fp32 (>=3600 B), which already exceeds the param savings of
#    dropping in_channels from 10 to k. A 9x9 crop + Pad path needs a (1,10,9,9)
#    fp32 Conv intermediate (3240 B), also > the savings.
#  * Grouped Conv can't help: out-ch0 needs input channels spanning indices 0..5,
#    forcing group=1, i.e. weight (10,10,3,3)=900.
# Hence 900 is optimal; no smaller exact graph exists. Builder intentionally does
# not emit an onnx (would only tie the current model).
if __name__ == "__main__":
    print("Task 095: current single-Conv (900) is already minimal; nothing to build.")
