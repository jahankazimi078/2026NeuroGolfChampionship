"""cw2 task224: draw inner bounding-rectangle ring through color-5 markers, in shape color.
Conv-free design intent, but a single 1x1-Conv color collapse is the cheapest single-channel grid.
opset-13, uint8/bool intermediates; exactly ONE float 30x30 (the conv color map).

Rule (verified 0-wrong on all 266 examples):
  idx0 = single-channel color grid (uint8).
  is5 = (idx0==5) markers; sc = shape color (the only color not in {0,5}); shape = (idx0==sc).
  inner band rows/cols = strictly between first & last marker line.
  ring = perimeter of [inner-rows x inner-cols].
  output = 5 where marker; else sc where (shape OR ring); else 0.
"""
import os, numpy as np, onnx
from onnx import helper, TensorProto as TP

H = W = 30
OUT_DIR = (str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/processed/campaign_w2_H/models')


def build():
    nodes, inits = [], []

    def C(name, arr, dtype):
        inits.append(helper.make_tensor(name, dtype, list(arr.shape), arr.flatten().tolist()))

    # --- collapse input one-hot to single-channel grid via 1x1 conv. weight = [1,2,..,10] so that
    #     padding (all-zero input)->0 (sentinel), in-grid background(ch0)->1, color c -> c+1.
    #     idx0 = vgu-1 (uint8): padding wraps to 255 (no channel matches -> all-zero one-hot, correct). ---
    wconv = np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1)
    C("wconv", wconv, TP.FLOAT)
    nodes.append(helper.make_node("Conv", ["input", "wconv"], ["vg"], name="vg"))  # (1,1,30,30) float
    nodes.append(helper.make_node("Cast", ["vg"], ["vgu"], to=TP.UINT8, name="vgu"))  # padding=0,bg=1,color c=c+1

    # --- masks (all in vgu-space: code = color+1) ---
    C("six_u", np.array(6, np.uint8), TP.UINT8)
    nodes.append(helper.make_node("Equal", ["vgu", "six_u"], ["is5"], name="is5"))  # markers: color5 -> code6

    # shape color sc: pvec=ReduceMax(input) over H,W -> (1,10,1,1); sum c*present(c) - 5.
    nodes.append(helper.make_node("ReduceMax", ["input"], ["pvec"], axes=[2, 3], keepdims=1, name="pvec"))
    C("codes", np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), TP.FLOAT)
    C("half", np.array(0.5, np.float32), TP.FLOAT)
    nodes.append(helper.make_node("Greater", ["pvec", "half"], ["pres"], name="pres"))
    nodes.append(helper.make_node("Cast", ["pres"], ["presf"], to=TP.FLOAT, name="presf"))
    nodes.append(helper.make_node("Mul", ["presf", "codes"], ["cw"], name="cw"))
    C("axC", np.array([1], np.int64), TP.INT64)
    nodes.append(helper.make_node("ReduceSum", ["cw", "axC"], ["csum"], keepdims=1, name="csum"))  # (1,1,1,1)
    # sc (color) = csum - 5 ; vgu-code of shape = sc+1 = csum - 4
    C("four_f", np.array(4.0, np.float32), TP.FLOAT)
    nodes.append(helper.make_node("Sub", ["csum", "four_f"], ["scf1"], name="scf1"))  # = sc+1
    nodes.append(helper.make_node("Cast", ["scf1"], ["scu1"], to=TP.UINT8, name="scu1"))  # (1,1,1,1) vgu code

    # shape cells = (vgu == sc+1)
    nodes.append(helper.make_node("Equal", ["vgu", "scu1"], ["shape"], name="shape"))  # bool

    # --- row/col marker presence (reduce is5 via float ch5 slice would add a float grid; instead
    #     cast is5 -> int32 only along the reduce? ReduceSum needs numeric. Use Cast is5->float then ReduceSum.
    #     is5f is 3600B float; to avoid that, reduce on uint8 is unsupported. Trick: reduce the conv on channel5.
    #     Cheaper: r5/c5 from ReduceMax(input ch5) but slicing adds 3600. Instead reduce is5 cast to float16? ReduceSum
    #     supports float16. is5f16 = 1800B (1,1,30,30 half). Acceptable but still big.
    #     Best: presence per row/col of markers via ReduceMax over the appropriate spatial axis of CH5 float.
    #     We already have pvec(channels). For spatial row/col we need a (1,1,30,*) reduction of channel-5 plane.
    #     Slice channel5 -> ch5 (1,1,30,30) float 3600 is one extra float grid. To keep ONE float grid total,
    #     derive r5/c5 from is5 by casting to float16 (1800B) then ReduceSum along axis. ---
    nodes.append(helper.make_node("Cast", ["is5"], ["is5h"], to=TP.FLOAT16, name="is5h"))  # 1800B
    C("ax3", np.array([3], np.int64), TP.INT64)
    C("ax2", np.array([2], np.int64), TP.INT64)
    nodes.append(helper.make_node("ReduceSum", ["is5h", "ax3"], ["r5s"], keepdims=1, name="r5s"))  # (1,1,30,1) f16
    nodes.append(helper.make_node("ReduceSum", ["is5h", "ax2"], ["c5s"], keepdims=1, name="c5s"))  # (1,1,1,30) f16
    C("half_h", np.array(0.5, np.float16), TP.FLOAT16)
    nodes.append(helper.make_node("Greater", ["r5s", "half_h"], ["r5b"], name="r5b"))  # bool (1,1,30,1)
    nodes.append(helper.make_node("Greater", ["c5s", "half_h"], ["c5b"], name="c5b"))  # bool (1,1,1,30)

    # --- inner band + edges via CumSum (float32 on 30-length vectors, tiny ~120B) ---
    C("one_h", np.array(1.0, np.float32), TP.FLOAT)

    def band(prefix, vb, axis):
        nodes.append(helper.make_node("Cast", [vb], [prefix + "f"], to=TP.FLOAT, name=prefix + "f"))
        C(prefix + "ax", np.array(axis, np.int64), TP.INT64)
        nodes.append(helper.make_node("CumSum", [prefix + "f", prefix + "ax"], [prefix + "L"], name=prefix + "L"))
        nodes.append(helper.make_node("CumSum", [prefix + "f", prefix + "ax"], [prefix + "R"], reverse=1, name=prefix + "R"))
        nodes.append(helper.make_node("GreaterOrEqual", [prefix + "L", "one_h"], [prefix + "Lge"], name=prefix + "Lge"))
        nodes.append(helper.make_node("GreaterOrEqual", [prefix + "R", "one_h"], [prefix + "Rge"], name=prefix + "Rge"))
        nodes.append(helper.make_node("And", [prefix + "Lge", prefix + "Rge"], [prefix + "outer"], name=prefix + "outer"))
        nodes.append(helper.make_node("Equal", [prefix + "L", "one_h"], [prefix + "L1"], name=prefix + "L1"))
        nodes.append(helper.make_node("Equal", [prefix + "R", "one_h"], [prefix + "R1"], name=prefix + "R1"))
        nodes.append(helper.make_node("Or", [prefix + "L1", prefix + "R1"], [prefix + "ext1"], name=prefix + "ext1"))
        nodes.append(helper.make_node("And", [prefix + "ext1", vb], [prefix + "extm"], name=prefix + "extm"))
        nodes.append(helper.make_node("Not", [prefix + "extm"], [prefix + "nextm"], name=prefix + "nextm"))
        nodes.append(helper.make_node("And", [prefix + "outer", prefix + "nextm"], [prefix + "in"], name=prefix + "in"))
        nodes.append(helper.make_node("Cast", [prefix + "in"], [prefix + "if"], to=TP.FLOAT, name=prefix + "if"))
        nodes.append(helper.make_node("CumSum", [prefix + "if", prefix + "ax"], [prefix + "iL"], name=prefix + "iL"))
        nodes.append(helper.make_node("CumSum", [prefix + "if", prefix + "ax"], [prefix + "iR"], reverse=1, name=prefix + "iR"))
        nodes.append(helper.make_node("Equal", [prefix + "iL", "one_h"], [prefix + "iL1"], name=prefix + "iL1"))
        nodes.append(helper.make_node("Equal", [prefix + "iR", "one_h"], [prefix + "iR1"], name=prefix + "iR1"))
        nodes.append(helper.make_node("Or", [prefix + "iL1", prefix + "iR1"], [prefix + "eraw"], name=prefix + "eraw"))
        nodes.append(helper.make_node("And", [prefix + "eraw", prefix + "in"], [prefix + "edge"], name=prefix + "edge"))
        return prefix + "in", prefix + "edge"

    rin, redge = band("r", "r5b", 2)
    cin, cedge = band("c", "c5b", 3)

    nodes.append(helper.make_node("And", [rin, cedge], ["ring_a"], name="ring_a"))
    nodes.append(helper.make_node("And", [redge, cin], ["ring_b"], name="ring_b"))
    nodes.append(helper.make_node("Or", ["ring_a", "ring_b"], ["ring"], name="ring"))  # (1,1,30,30) bool

    # scmask = shape OR ring (shape already excludes markers since marker color is 5 != sc)
    nodes.append(helper.make_node("Or", ["shape", "ring"], ["scmask"], name="scmask"))

    # assemble idx in vgu-space (code = color+1; 0 = no-output sentinel since rng starts at 1):
    #   start from vgu (so in-grid background keeps code 1 -> channel0; padding stays 0 -> all-zero).
    #   where scmask -> scu1 (shape color code); where is5 -> 6 (already in vgu, so keep). Use vgu as base.
    nodes.append(helper.make_node("Where", ["scmask", "scu1", "vgu"], ["idx"], name="idx"))

    # final one-hot output (FREE): channel c set where idx == c+1
    C("rng", np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1), TP.UINT8)
    nodes.append(helper.make_node("Equal", ["idx", "rng"], ["output"], name="output"))

    graph = helper.make_graph(
        nodes, "cw2_224",
        [helper.make_tensor_value_info("input", TP.FLOAT, [1, 10, H, W])],
        [helper.make_tensor_value_info("output", TP.BOOL, [1, 10, H, W])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    m.ir_version = 7
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "task224.onnx")
    onnx.save(m, path)
    return path


if __name__ == "__main__":
    print("wrote", build())
