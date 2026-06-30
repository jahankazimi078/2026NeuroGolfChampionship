"""cw2 task097: remove isolated foreground pixels (no 8-connected foreground neighbor); keep the rest.
Conv-free, opset-13. Only logical/selection ops on uint8/bool grids (NO arithmetic on 30x30),
so the single 1x1-Conv color collapse (float 3600 -> uint8 900) is the only float 30x30.

Rule (verified 0-wrong on all 267 examples):
  keep[r,c] = fg[r,c] AND (any of 8 neighbors is fg). output keeps original color where keep, else background.
"""
import os, numpy as np, onnx
from onnx import helper, TensorProto as TP

H = W = 30
OUT_DIR = (str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/processed/campaign_w2_H/models')


def build():
    nodes, inits = [], []

    def C(name, arr, dtype):
        inits.append(helper.make_tensor(name, dtype, list(arr.shape), arr.flatten().tolist()))

    # collapse: weight [1..10] -> padding 0, bg(ch0) 1, color c -> c+1
    C("wconv", np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1), TP.FLOAT)
    nodes.append(helper.make_node("Conv", ["input", "wconv"], ["vg"], name="vg"))  # (1,1,30,30) f32
    nodes.append(helper.make_node("Cast", ["vg"], ["vgu"], to=TP.UINT8, name="vgu"))  # uint8 codes

    C("one_u", np.array(1, np.uint8), TP.UINT8)
    C("zero_u", np.array(0, np.uint8), TP.UINT8)
    nodes.append(helper.make_node("Greater", ["vgu", "one_u"], ["fg"], name="fg"))  # colored (code>=2) bool
    nodes.append(helper.make_node("Greater", ["vgu", "zero_u"], ["ingrid"], name="ingrid"))  # bool

    # pad fg with False border -> (1,1,32,32), then 8 neighbor-shifted 30x30 slices, OR'd.
    C("pads", np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), TP.INT64)  # pad H,W by 1 each side
    C("false_b", np.array(False), TP.BOOL)
    nodes.append(helper.make_node("Pad", ["fg", "pads", "false_b"], ["fgp"], mode="constant", name="fgp"))  # (1,1,32,32)

    C("ax23", np.array([2, 3], np.int64), TP.INT64)
    offsets = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]  # exclude center (1,1)
    nb_names = []
    for k, (dr, dc) in enumerate(offsets):
        C(f"st{k}", np.array([dr, dc], np.int64), TP.INT64)
        C(f"en{k}", np.array([dr + 30, dc + 30], np.int64), TP.INT64)
        nodes.append(helper.make_node("Slice", ["fgp", f"st{k}", f"en{k}", "ax23"], [f"nb{k}"], name=f"nb{k}"))
        nb_names.append(f"nb{k}")
    # OR all 8 neighbor masks
    cur = nb_names[0]
    for k in range(1, len(nb_names)):
        out = f"or{k}" if k < len(nb_names) - 1 else "hasnb"
        nodes.append(helper.make_node("Or", [cur, nb_names[k]], [out], name=out))
        cur = out

    nodes.append(helper.make_node("And", ["fg", "hasnb"], ["keep"], name="keep"))  # bool

    # idx (uint8 code-space): keep -> vgu (original color code); else background code (1 in grid, 0 padding)
    nodes.append(helper.make_node("Where", ["ingrid", "one_u", "zero_u"], ["bgcode"], name="bgcode"))
    nodes.append(helper.make_node("Where", ["keep", "vgu", "bgcode"], ["idx"], name="idx"))  # uint8

    # final one-hot output: channel c set where idx == c+1
    C("rng", np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1), TP.UINT8)
    nodes.append(helper.make_node("Equal", ["idx", "rng"], ["output"], name="output"))

    graph = helper.make_graph(
        nodes, "cw2_097",
        [helper.make_tensor_value_info("input", TP.FLOAT, [1, 10, H, W])],
        [helper.make_tensor_value_info("output", TP.BOOL, [1, 10, H, W])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    m.ir_version = 7
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "task097.onnx")
    onnx.save(m, path)
    return path


if __name__ == "__main__":
    print("wrote", build())
