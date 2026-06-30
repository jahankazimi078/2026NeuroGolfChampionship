#!/usr/bin/env python3
"""Task 7 minimal rebuild: anti-diagonal stripe fill (family=tile).

Rule (verified 266/266 in numpy + ORT): every example is 7x7.  The output cell
(h,w) is colored by the input color of its anti-diagonal class k=(h+w)%3.  Each
input always contains, for each of the 3 classes, exactly one nonzero color on
some cell of that class (no conflicts, all 3 classes present -> the class->color
map is fully determined), and the output tiles that map over the whole 7x7 grid:
  out[h][w] = color_of_class((h+w)%3).

Graph (opset 12, 5 nodes), cost mem+params = 5467 (beats current 7271 ~16.11pt):
  Slice  input[:, :, :7, :7]                 -> s   (1,10,7,7) f32   1960B
  Cast   s -> fp16                            -> sh  (1,10,7,7) f16    980B
  Conv   group=10, W(30,1,7,7)                -> cnt (1,30,1,1) f16     60B
  ConvTranspose group=10, W (SHARED)          -> small (1,10,7,7) f16  980B
  Pad    small [.., 23, 23]                   -> output (1,10,30,30) f16  FREE

W is a single SHARED initializer (counted once = 1470 params).  For input
channel c (color c) and class k, output index c*3+k carries a 7x7 kernel equal
to the class-k membership mask 1[(h+w)%3==k].  Rows for c==0 are left zero so
channel 0 (background) never fires -- this also makes the ConvTranspose leave
output channel 0 at 0 (correct), so no separate mask/Mul is needed.

The Conv reduces the 7x7 slice to cnt[c,k] = count of color-c cells in class k
(>0 exactly for the one real color of class k).  The ConvTranspose with the same
shared kernel re-tiles cnt back over the 7x7 frame: small[c,h,w]=cnt[c,(h+w)%3],
so small[c,h,w] > 0 iff c is the color of class (h+w)%3.  Pad places the 7x7
block at the top-left of a 30x30 frame (pad region stays 0 -> all channels <=0
outside the grid).  Output dtype fp16 is fine (harness thresholds >0); class
counts <= 17 are exact in fp16.
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task007.onnx"
TASK = 7


def build():
    # shared grouped kernel (30,1,7,7): out index c*3+k = class-k membership mask.
    # rows for c==0 left zero so background channel never fires.
    W = np.zeros((30, 1, 7, 7), np.float16)
    for c in range(1, 10):
        for k in range(3):
            for h in range(7):
                for w in range(7):
                    if (h + w) % 3 == k:
                        W[c * 3 + k, 0, h, w] = 1.0
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["s"]),
        helper.make_node("Cast", ["s"], ["sh"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["sh", "W"], ["cnt"],
                         group=10, kernel_shape=[7, 7]),
        helper.make_node("ConvTranspose", ["cnt", "W"], ["small"],
                         group=10, kernel_shape=[7, 7]),
        helper.make_node("Pad", ["small", "pads"], ["output"]),
    ]
    inits = [
        helper.make_tensor("st", TensorProto.INT64, [3], [0, 0, 0]),
        helper.make_tensor("en", TensorProto.INT64, [3], [10, 7, 7]),
        helper.make_tensor("ax", TensorProto.INT64, [3], [1, 2, 3]),
        helper.make_tensor("W", TensorProto.FLOAT16, [30, 1, 7, 7],
                           W.flatten().view(np.uint16).tolist()),
        helper.make_tensor("pads", TensorProto.INT64, [8],
                           [0, 0, 0, 0, 0, 0, 23, 23]),
    ]
    graph = helper.make_graph(
        nodes, "t7_diag_tile",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16,
                                       [1, 10, 30, 30])],
        inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    """Pure-numpy rule check on every example."""
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task007.json"))
    bad = 0
    total = 0
    for split in ("train", "test", "arc-gen"):
        for e in task[split]:
            total += 1
            inp = np.array(e["input"])
            H, W_ = inp.shape
            color = {}
            for h in range(H):
                for w in range(W_):
                    if inp[h, w] != 0:
                        color[(h + w) % 3] = inp[h, w]
            pred = np.zeros((H, W_), int)
            for h in range(H):
                for w in range(W_):
                    pred[h, w] = color[(h + w) % 3]
            if not np.array_equal(pred, np.array(e["output"])):
                bad += 1
    print(f"numpy rule: {bad} wrong of {total}")
    return bad == 0


def main():
    assert verify_numpy(), "numpy rule failed"
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"score_model: wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    assert wrong == 0 and (mem + params) < 7271


if __name__ == "__main__":
    main()
