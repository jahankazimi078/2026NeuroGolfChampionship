#!/usr/bin/env python3
"""Task 259 minimal rebuild: crop bbox of non-1 cells, map color 1 -> 0.

Rule (VERIFIED 266/266 in numpy on train+test+arc-gen): the input is a square
grid (side 5-7) on a background of color 1.  Output = the bounding box of all
non-1 cells (always 2-3 high x 2-3 wide), with background color 1 re-mapped to 0
(all other colors kept).  1s INSIDE the bbox are kept as 0 (gaps preserved).

Value-plane crop (everything 1-channel until the final one-hot decode):
  xs   = Slice(input, rows/cols 0:7)                 (1,10,7,7)  max grid 7x7
  q    = Conv1x1(xs, w=[0..9])                        (1,1,7,7)   color index
  nb   = Greater(q, 1.5)                              (1,1,7,7)   1 = non-bg cell
  arow = ReduceMax(nb over cols) -> (7,) ; acol -> (7,)
  Sr/Sc selection matrices pick the contiguous bbox range r0..r0+2 capped at r1:
     r0 = min active idx, r1 = max active idx
     Sr[k,i] = (i == r0+k) AND (r0+k <= r1)           (3,7) / (7,3)
  qr = MatMul(Sr, q)  (1,1,3,7) ; qc = MatMul(qr, Sc)  (1,1,3,3)   cropped values
  oh = Equal(qc, rng) where rng=[1,-1,2,3,4,5,6,7,8,9] (1,10,1,1)  -> (1,10,3,3) bool
        channel 0 fires where value==1 (color 1 -> 0); channels 2-9 where ==c;
        channel 1 never (target -1); unused selector cells value 0 -> no fire.
  output = Pad(oh -> (1,10,30,30), value False)       harness thresholds >0 (FREE)

Unused selector rows/cols are all-zero -> cropped value 0 -> no channel fires, so
the pad region (outside the cropped grid) stays <=0 as required.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task259.onnx"
TASK = 259
G = 7        # max input grid side
K = 3        # max output side (bbox 2-3)
BIG = 100.0


def build():
    idx = np.arange(G, dtype=np.float32)            # 0..6
    # drop input channel 0 (contributes nothing): cmap weight over channels 1..9
    cmap = np.arange(1, 10, dtype=np.float32).reshape(1, 9, 1, 1)   # Conv weight
    rng = np.array([1, -1, 2, 3, 4, 5, 6, 7, 8, 9],
                   np.float32).reshape(1, 10, 1, 1)
    init = [
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "sl_s"),
        numpy_helper.from_array(np.array([10, G, G], np.int64), "sl_e"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_a"),
        numpy_helper.from_array(cmap, "cmap"),
        numpy_helper.from_array(np.array(1.5, np.float32), "thr"),
        numpy_helper.from_array(idx.copy(), "idx_flat"),           # (7,)
        numpy_helper.from_array(idx.reshape(G, 1), "idx_col"),     # (7,1)
        numpy_helper.from_array(idx.reshape(1, G), "idx_row"),     # (1,7)
        numpy_helper.from_array(np.array([[0.0], [1.0], [2.0]], np.float32), "kcol"),  # (3,1)
        numpy_helper.from_array(np.array([[0.0, 1.0, 2.0]], np.float32), "krow"),      # (1,3)
        numpy_helper.from_array(np.array(BIG, np.float32), "big"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(rng, "rng"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "pf"),
    ]

    nodes = []
    nodes.append(helper.make_node("Slice", ["input", "sl_s", "sl_e", "sl_a"], ["xs"]))  # (1,9,7,7)
    nodes.append(helper.make_node("Conv", ["xs", "cmap"], ["q"]))          # (1,1,7,7) color index
    # active row/col = any cell with color >= 2 (non-background) in that row/col
    nodes.append(helper.make_node("ReduceMax", ["q"], ["qrow"], axes=[0, 1, 3], keepdims=0))  # (7,)
    nodes.append(helper.make_node("ReduceMax", ["q"], ["qcol"], axes=[0, 1, 2], keepdims=0))  # (7,)
    nodes.append(helper.make_node("Greater", ["qrow", "thr"], ["arowb"]))
    nodes.append(helper.make_node("Cast", ["arowb"], ["arow"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Greater", ["qcol", "thr"], ["acolb"]))
    nodes.append(helper.make_node("Cast", ["acolb"], ["acol"], to=TensorProto.FLOAT))

    def selector(active, prefix, out_name, kvec_name, axis_idx):
        # r0 = min active idx ; r1 = max active idx  (active in {0,1})
        nodes.append(helper.make_node("Mul", [active, "big"], [f"{prefix}_aB"]))
        nodes.append(helper.make_node("Sub", ["big", f"{prefix}_aB"], [f"{prefix}_pen"]))   # (1-active)*BIG
        nodes.append(helper.make_node("Add", ["idx_flat", f"{prefix}_pen"], [f"{prefix}_lo"]))
        nodes.append(helper.make_node("ReduceMin", [f"{prefix}_lo"], [f"{prefix}_r0"], keepdims=0))
        nodes.append(helper.make_node("Sub", ["idx_flat", f"{prefix}_pen"], [f"{prefix}_hi"]))
        nodes.append(helper.make_node("ReduceMax", [f"{prefix}_hi"], [f"{prefix}_r1"], keepdims=0))
        nodes.append(helper.make_node("Add", [kvec_name, f"{prefix}_r0"], [f"{prefix}_tgt"]))  # r0+k
        nodes.append(helper.make_node("LessOrEqual", [f"{prefix}_tgt", f"{prefix}_r1"], [f"{prefix}_valb"]))
        nodes.append(helper.make_node("Cast", [f"{prefix}_valb"], [f"{prefix}_val"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Sub", [axis_idx, f"{prefix}_tgt"], [f"{prefix}_d"]))
        nodes.append(helper.make_node("Abs", [f"{prefix}_d"], [f"{prefix}_ad"]))
        nodes.append(helper.make_node("Less", [f"{prefix}_ad", "half"], [f"{prefix}_eqb"]))
        nodes.append(helper.make_node("Cast", [f"{prefix}_eqb"], [f"{prefix}_eq"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Mul", [f"{prefix}_eq", f"{prefix}_val"], [out_name]))

    selector("arow", "r", "Sr", "kcol", "idx_row")   # Sr (3,7)
    selector("acol", "c", "Sc", "krow", "idx_col")   # Sc (7,3)

    nodes.append(helper.make_node("MatMul", ["Sr", "q"], ["qr"]))    # (1,1,3,7)
    nodes.append(helper.make_node("MatMul", ["qr", "Sc"], ["qc"]))   # (1,1,3,3)
    nodes.append(helper.make_node("Equal", ["qc", "rng"], ["ohb"]))   # (1,10,3,3) bool
    nodes.append(helper.make_node("Cast", ["ohb"], ["oh"], to=TensorProto.UINT8))
    nodes.append(helper.make_node("Pad", ["oh", "pads", "pf"], ["output"], mode="constant"))

    graph = helper.make_graph(
        nodes, "t259_bbox_crop",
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
    if mem is None:
        print(f"wrong={wrong} mem=None (unmeasurable)")
        return wrong, mem, params, points
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
