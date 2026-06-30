"""Task 204 golf: interior-fill of rectangle outlines.

Rule (numpy-verified 0-wrong over all 268 examples):
  - Input contains only colors 0 (bg) and 1 (rectangle outlines), grids <= 20x20.
  - Each non-border background component that does not touch the grid edge is a
    rectangle interior. It is square with side s.
  - Fill color: odd s -> 7, even s -> 2.

Implementation reuses the MaxPool index-propagation interior detector from the
prior best model (53711083), but eliminates redundant tensors:
  - inputs are only {0,1}, so bg = Not(m1) instead of a second f32 Slice (saves
    the 1600B ch0_f32 tensor + the bg Greater).
  - present = m1 OR bg is always true, so L = Where(present, lab, USENT) == lab;
    drop present (400B) and L (400B) and feed lab straight into Pad.
Net: removes ch0_f32 (1600), present (400), L (400) = 2400B of intermediates.
"""
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

OUT = (str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/processed/campaign_w2_B/models/task204.onnx')

H = W = 20  # working window (inputs <= 20x20)

def f16(name, arr):
    return numpy_helper.from_array(np.array(arr, np.float16), name)

inits = []
# slice channel 1 (the outline color) from input -> f32 [1,1,20,20]
inits.append(numpy_helper.from_array(np.array([0,1,0,0], np.int64), "cs1"))
inits.append(numpy_helper.from_array(np.array([1,2,H,W], np.int64), "ce1"))
# row/col index ramps
rowidx = np.arange(H, dtype=np.float16).reshape(1,1,H,1)
inits.append(numpy_helper.from_array(rowidx, "rowidx"))
inits.append(numpy_helper.from_array(-rowidx, "nrowidx"))
colidx = np.arange(W, dtype=np.float16).reshape(1,1,1,W)
inits.append(numpy_helper.from_array(colidx, "colidx"))
inits.append(numpy_helper.from_array(-colidx, "ncolidx"))
inits.append(f16("NEG", -100.0))
inits.append(f16("NEGH", -50.0))
inits.append(numpy_helper.from_array(np.array(0.5, np.float32), "HALF32"))
inits.append(f16("TWO", 2.0))
inits.append(f16("ZERO", 0.0))
for nm,v in [("U0",0),("U1",1),("U2",2),("U7",7),("USENT",250)]:
    inits.append(numpy_helper.from_array(np.array(v, np.uint8), nm))
inits.append(numpy_helper.from_array(np.array([0,0,0,0,0,0,30-H,30-W], np.int64), "outpads"))
inits.append(numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1,10,1,1), "rng"))

N = []
N.append(helper.make_node("Slice", ["input","cs1","ce1"], ["m1_f32"]))
N.append(helper.make_node("Greater", ["m1_f32","HALF32"], ["m1"]))
# bg = Not(m1)  (inputs are only {0,1})
N.append(helper.make_node("Not", ["m1"], ["bg"]))

def maxpool(inp, out, ks, pads):
    N.append(helper.make_node("MaxPool", [inp], [out],
                              kernel_shape=ks, pads=pads, strides=[1,1]))

# distance-to-wall index propagation
N.append(helper.make_node("Where", ["m1","rowidx","NEG"], ["pr"]))
maxpool("pr","r_top",[H,1],[H-1,0,0,0])      # nearest 1 at-or-above (row index)
N.append(helper.make_node("Where", ["m1","nrowidx","NEG"], ["nr"]))
maxpool("nr","sr",[H,1],[0,0,H-1,0])         # nearest 1 below (neg index)
N.append(helper.make_node("Where", ["m1","colidx","NEG"], ["pc"]))
maxpool("pc","c_lft",[1,W],[0,W-1,0,0])      # nearest 1 left
N.append(helper.make_node("Where", ["m1","ncolidx","NEG"], ["nc"]))
maxpool("nc","sc",[1,W],[0,0,0,W-1])         # nearest 1 right

N.append(helper.make_node("Greater", ["r_top","NEGH"], ["has_ab"]))
N.append(helper.make_node("Greater", ["sr","NEGH"], ["has_be"]))
N.append(helper.make_node("Greater", ["c_lft","NEGH"], ["has_lf"]))
N.append(helper.make_node("Greater", ["sc","NEGH"], ["has_rt"]))
N.append(helper.make_node("And", ["bg","has_ab"], ["i1"]))
N.append(helper.make_node("And", ["i1","has_be"], ["i2"]))
N.append(helper.make_node("And", ["i2","has_lf"], ["i3"]))
N.append(helper.make_node("And", ["i3","has_rt"], ["interior"]))

# spans (sr is negated below-index; r_top is above-index): vs = sr + r_top
N.append(helper.make_node("Add", ["sr","r_top"], ["vs"]))
N.append(helper.make_node("Add", ["sc","c_lft"], ["hs"]))
N.append(helper.make_node("Equal", ["vs","hs"], ["square"]))
N.append(helper.make_node("Mod", ["vs","TWO"], ["rem"], fmod=1))
N.append(helper.make_node("Equal", ["rem","ZERO"], ["is_even"]))
N.append(helper.make_node("And", ["interior","square"], ["fillable"]))
N.append(helper.make_node("Where", ["is_even","U7","U2"], ["fillval"]))
N.append(helper.make_node("Where", ["m1","U1","U0"], ["base"]))
N.append(helper.make_node("Where", ["fillable","fillval","base"], ["lab"]))
# present is always true (inputs only {0,1}); feed lab straight to Pad
N.append(helper.make_node("Pad", ["lab","outpads","USENT"], ["L30"]))
N.append(helper.make_node("Equal", ["L30","rng"], ["output"]))

graph = helper.make_graph(
    N, "task204",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1,10,30,30])],
    [helper.make_tensor_value_info("output", TensorProto.BOOL, [1,10,30,30])],
    inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("",13)])
model.ir_version = 7
onnx.save(model, OUT)
print("saved", OUT)
