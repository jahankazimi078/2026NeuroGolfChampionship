#!/usr/bin/env python
"""task289: output = kron(3x3 input, ones(s,s)) where s = #distinct nonzero colors (2..5).

Minimal ONNX construction (opset 13), cost ~1802 (mem 1727 + params 75):
  1. Slice input -> (1,10,3,3) fp32                                [6p, 360B]
  2. ReduceMax axes(0,2,3) -> presence (10,) fp32                  [40B]
  3. MatMul w (10,1)=[0,1x9] -> s (1,) fp32  (# distinct nonzero)  [10p, 4B]
  4. Cast s -> fp16 (1,)                                           [2B]
  5. Div arange30_fp16 / s -> (30,) fp16                           [30p, 60B]
  6. Clip max=3.0 -> (30,) fp16  (rows/cols >= 3s -> sentinel idx) [1p, 60B]
  7. Cast -> int32 idx (30,)                                       [120B]
  8. Conv w (1,10,1,1)=[1..10] -> color+1 grid (1,1,3,3) fp32      [10p, 36B]
  9. Cast -> int8 (1,1,3,3)                                        [9B]
 10. Pad zeros to (1,1,4,4) int8 (sentinel row/col = 0)            [8p, 16B]
 11. Gather rows axis=2 idx -> (1,1,30,4) int8                     [120B]
 12. Gather cols axis=3 idx -> (1,1,30,30) int8                    [900B]
 13. Equal vs (10,1,1)=[1..10] -> output (1,10,30,30) bool         [10p, FREE]
Sentinel 0 matches no channel constant -> all-false outside the 3s x 3s region.
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = ROOT + "/data/processed/rebuild_w1/task289.onnx"


def build():
    f16 = TensorProto.FLOAT16

    def t(name, dtype, dims, vals):
        return helper.make_tensor(name, dtype, dims, vals)

    inits = [
        t("st", TensorProto.INT64, [2], [0, 0]),
        t("en", TensorProto.INT64, [2], [3, 3]),
        t("ax", TensorProto.INT64, [2], [2, 3]),
        t("Wp", TensorProto.FLOAT, [10, 1], [0.0] + [1.0] * 9),
        helper.make_tensor("AR", f16, [30], np.arange(30, dtype=np.float16)),
        helper.make_tensor("MX", f16, [], np.array(3.0, dtype=np.float16)),
        t("WV", TensorProto.FLOAT, [1, 10, 1, 1], [float(c + 1) for c in range(10)]),
        t("PD", TensorProto.INT64, [8], [0, 0, 0, 0, 0, 0, 1, 1]),
        t("CC", TensorProto.INT8, [10, 1, 1], [c + 1 for c in range(10)]),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["sl"]),
        helper.make_node("ReduceMax", ["sl"], ["pres"], axes=[0, 2, 3], keepdims=0),
        helper.make_node("MatMul", ["pres", "Wp"], ["s1"]),
        helper.make_node("Cast", ["s1"], ["s16"], to=f16),
        helper.make_node("Div", ["AR", "s16"], ["q"]),
        helper.make_node("Clip", ["q", "", "MX"], ["qc"]),
        helper.make_node("Cast", ["qc"], ["idx"], to=TensorProto.INT32),
        helper.make_node("Conv", ["sl", "WV"], ["vals"]),
        helper.make_node("Cast", ["vals"], ["v8"], to=TensorProto.INT8),
        helper.make_node("Pad", ["v8", "PD"], ["vp"]),
        helper.make_node("Gather", ["vp", "idx"], ["g1"], axis=2),
        helper.make_node("Gather", ["g1", "idx"], ["g2"], axis=3),
        helper.make_node("Equal", ["g2", "CC"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t289",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(
        graph, ir_version=8,
        opset_imports=[helper.make_opsetid("", 13)],
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    model = build()
    onnx.save(model, OUT)
    print("saved", OUT)

    sys.path.insert(0, ROOT + "/scripts")
    from golf_equiv import score_model, equivalent
    wrong, mem, params, points = score_model(OUT, 289)
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    assert wrong == 0, "model not exact"
    ref = ROOT + "/best_solution/runs/53581199/models/task289.onnx"
    ok, agree, total = equivalent(OUT, ref, 289, n=800)
    print(f"equiv ok={ok} agree={agree}/{total}")


if __name__ == "__main__":
    main()
