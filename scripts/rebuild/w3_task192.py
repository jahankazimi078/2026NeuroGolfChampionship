#!/usr/bin/env python3
"""Task 192 minimal rebuild: denoise / fill rectangle interior (fill family).

Rule (verified 265/265 in numpy): exactly two nonzero colors per grid -- the
rectangle color R (most frequent nonzero) and the noise color N (least frequent
nonzero, never 4-adjacent to itself). Every R cell stays R. Every N cell becomes
R iff it has an R neighbour on BOTH axes -- i.e. (up==R or down==R) AND
(left==R or right==R) -- which holds exactly when the N pixel sits inside a solid
R rectangle; otherwise the N cell becomes 0. Output palette is {0, R}.

On the rectangle presence mask Mr = (colour == R):
  hb = (Mr shifted left OR shifted right)   horizontal R neighbour exists
  vb = (Mr shifted up   OR shifted down)    vertical   R neighbour exists
  out_R = Mr OR (noise AND hb AND vb)        where noise = nonzero AND not Mr
  output cell = R where out_R, else 0 (inside grid); pad cells stay all-0.

All grids are <= 20x20 (verified over all 265 examples), so all per-cell logic is
done on a C x C crop (C=22, +2 margin). Only TWO 30x30 f32 planes are formed from
the (free) input -- the colour-index plane idx (1x1 Conv with weight [0..9]) and
the in-grid plane pres (ReduceSum over channels); everything downstream is the
cropped idx (f32) plus bool/fp16. The final colour map is Pad'd back to 30x30 and
decoded. The (1,10,30,30) input and (1,10,30,30) output tensors are FREE.

Graph (opset 12):
  cnt   = ReduceSum(input, axes=[0,2,3]); ridx = ArgMax(cnt[1:10])+1   rect R
  idxc  = Conv(input,[0..9])[:C,:C]                  (1,1,C,C) f32  colour value
  presb = Greater(ReduceSum(input,ax1),0.5)[:C,:C]   (1,1,C,C) bool in-grid
  Mrb   = Abs(idxc - R) < 0.5                         (1,1,C,C) bool rect mask
  nz    = idxc > 0.5                                  (1,1,C,C) bool nonzero
  hb,vb = Greater(Conv(Cast(Mrb,f16),[1,0,1]),0.5)    (1,1,C,C) bool
  noise = nz AND NOT Mrb ; out_R = Mrb OR (noise AND hb AND vb)
  M     = Pad( Where(presb, Where(out_R,Rcol,0), 255), 255 )  (1,1,30,30) u8
  out   = Equal(M, [0..9] (1,10,1,1) u8)              (1,10,30,30) bool (FREE)
Channel 0 fires at in-grid background; channel R fires at out_R cells; sentinel
255 (Pad ring + crop's own out-of-grid cells) matches no channel.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task192.onnx"
TASK = 192
C = 22  # crop side (grids are <=20x20; +2 margin)


def build():
    f16 = TensorProto.FLOAT16
    idxw = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # colour weight
    hker = np.array([1, 0, 1], np.float16).reshape(1, 1, 1, 3)
    vker = np.array([1, 0, 1], np.float16).reshape(1, 1, 3, 1)
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([10], np.int64), "s10"),
        numpy_helper.from_array(np.array([0, 0], np.int64), "zz"),
        numpy_helper.from_array(np.array([C, C], np.int64), "eCC"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "axHW"),
        numpy_helper.from_array(np.array(1, np.int64), "i1"),
        numpy_helper.from_array(idxw, "idxw"),
        numpy_helper.from_array(hker, "hker"),
        numpy_helper.from_array(vker, "vker"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(0.5, np.float16), "halfh"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - C, 30 - C], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # rect colour R = most-frequent nonzero colour
        helper.make_node("ReduceSum", ["input"], ["cnt"], axes=[0, 2, 3],
                         keepdims=0),
        helper.make_node("Slice", ["cnt", "s1", "s10"], ["cntpos"]),
        helper.make_node("ArgMax", ["cntpos"], ["am"], axis=0, keepdims=0),
        helper.make_node("Add", ["am", "i1"], ["ridx0"]),
        helper.make_node("Cast", ["ridx0"], ["Rf"], to=TensorProto.FLOAT),
        # colour-index plane (Conv 1x1 with weight [0..9]) cropped to C x C
        helper.make_node("Conv", ["input", "idxw"], ["idx30"]),
        helper.make_node("Slice", ["idx30", "zz", "eCC", "axHW"], ["idxc"]),
        # rect mask Mrb = (idxc == R) ; nonzero nz = idxc > 0.5
        # idxc is exact integer (one-hot Conv), so Equal on f32 is exact
        helper.make_node("Equal", ["idxc", "Rf"], ["Mrb"]),
        helper.make_node("Greater", ["idxc", "half"], ["nz"]),
        # in-grid mask presb
        helper.make_node("ReduceSum", ["input"], ["pres30"], axes=[1],
                         keepdims=1),
        helper.make_node("Greater", ["pres30", "half"], ["presb30"]),
        helper.make_node("Slice", ["presb30", "zz", "eCC", "axHW"], ["presb"]),
        # horizontal / vertical R-neighbour existence via Conv on f16 rect mask
        helper.make_node("Cast", ["Mrb"], ["Mrf"], to=f16),
        helper.make_node("Conv", ["Mrf", "hker"], ["hcount"],
                         pads=[0, 1, 0, 1]),
        helper.make_node("Conv", ["Mrf", "vker"], ["vcount"],
                         pads=[1, 0, 1, 0]),
        helper.make_node("Greater", ["hcount", "halfh"], ["hb"]),
        helper.make_node("Greater", ["vcount", "halfh"], ["vb"]),
        # noise = nonzero AND not rect ; fill = noise AND hb AND vb
        helper.make_node("Not", ["Mrb"], ["notMr"]),
        helper.make_node("And", ["nz", "notMr"], ["noise"]),
        helper.make_node("And", ["noise", "hb"], ["nh"]),
        helper.make_node("And", ["nh", "vb"], ["fill"]),
        helper.make_node("Or", ["Mrb", "fill"], ["outR"]),
        # colour map, pad to 30x30, decode (output free)
        helper.make_node("Cast", ["ridx0"], ["Rcol"], to=TensorProto.UINT8),
        helper.make_node("Where", ["outR", "Rcol", "u0"], ["Minner"]),
        helper.make_node("Where", ["presb", "Minner", "sent"], ["Mc"]),
        helper.make_node("Pad", ["Mc", "pads", "sent"], ["M"]),
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t192_fill_rect",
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
