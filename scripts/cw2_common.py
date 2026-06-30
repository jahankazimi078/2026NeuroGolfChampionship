"""Shared helpers for campaign wave-2 conv-free opset-13 builders."""
import numpy as np, onnx
from onnx import helper, TensorProto, numpy_helper

OPSET = [helper.make_operatorsetid("", 13)]
IR = 7

def t_in():
    return helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])

def t_out():
    return helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])

def collapse_uint8(nodes, inits, out="g"):
    """Collapse one-hot input (1,10,30,30) float -> uint8 color grid (1,30,30).
    1x1 conv with weights [0..9] -> float (1,1,30,30) (3600B peak), cast uint8 (900B)."""
    w = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    inits.append(numpy_helper.from_array(w, "collapse_w"))
    nodes.append(helper.make_node("Conv", ["input", "collapse_w"], ["g_f"], kernel_shape=[1, 1]))
    nodes.append(helper.make_node("Cast", ["g_f"], ["g_4d"], to=TensorProto.UINT8))
    inits.append(numpy_helper.from_array(np.array([1], np.int64), "ax1"))
    nodes.append(helper.make_node("Squeeze", ["g_4d", "ax1"], [out]))
    return out

def valid_mask(nodes, inits, out="valid"):
    """bool (1,30,30): True where the input had any one-hot channel set (a real cell).
    Padding cells (all channels 0) -> False, must become sentinel 10 in output."""
    nodes.append(helper.make_node("ReduceMax", ["input"], ["valid_f"], axes=[1], keepdims=0))
    inits.append(numpy_helper.from_array(np.float32(0.0), "vzero"))
    nodes.append(helper.make_node("Greater", ["valid_f", "vzero"], [out]))  # (1,30,30)
    return out

def emit_output(nodes, inits, idx_name, valid_name=None):
    if valid_name is not None:
        # where not valid, set idx to 200 (no rng match -> all-false -> sentinel 10)
        inits.append(numpy_helper.from_array(np.uint8(200), "sentinel200"))
        nodes.append(helper.make_node("Where", [valid_name, idx_name, "sentinel200"], ["idx_v"]))
        idx_name = "idx_v"
    inits.append(numpy_helper.from_array(np.array([1], np.int64), "ax1o"))
    nodes.append(helper.make_node("Unsqueeze", [idx_name, "ax1o"], ["idx_u"]))
    rng = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)
    inits.append(numpy_helper.from_array(rng, "rng10"))
    nodes.append(helper.make_node("Equal", ["idx_u", "rng10"], ["output"]))

def save(nodes, inits, path):
    g = helper.make_graph(nodes, "g", [t_in()], [t_out()], inits)
    m = helper.make_model(g, opset_imports=OPSET, ir_version=IR)
    onnx.save(m, path)
    return path

def valid_mask_cheap(nodes, inits, g_uint8, out="valid"):
    """Cheaper validity: valid = (g>0) OR (channel0 plane > 0).
    Slices only channel-0 (900B float) instead of a full ReduceMax (3600B)."""
    inits.append(numpy_helper.from_array(np.array([0],np.int64),"ch0s"))
    inits.append(numpy_helper.from_array(np.array([1],np.int64),"ch0e"))
    inits.append(numpy_helper.from_array(np.array([1],np.int64),"ch0ax"))
    nodes.append(helper.make_node("Slice",["input","ch0s","ch0e","ch0ax"],["ch0_4d"]))  # (1,1,30,30) 3600
    inits.append(numpy_helper.from_array(np.float32(0.0),"vzero2"))
    nodes.append(helper.make_node("Greater",["ch0_4d","vzero2"],["isbg0_4d"]))  # bool (1,1,30,30) 900
    inits.append(numpy_helper.from_array(np.array([1],np.int64),"vax1"))
    nodes.append(helper.make_node("Squeeze",["isbg0_4d","vax1"],["isbg0"]))  # bool (1,30,30) 900
    inits.append(numpy_helper.from_array(np.uint8(0),"vu0"))
    nodes.append(helper.make_node("Greater",[g_uint8,"vu0"],["isnz"]))
    nodes.append(helper.make_node("Or",["isbg0","isnz"],[out]))
    return out

def collapse_plus1(nodes, inits, out="gp"):
    """Conv weights [1..10] -> g+1 where g=color for REAL cells, 0 for padding.
    Single float (1,1,30,30). out (uint8 1,1,30,30) holds color+1 (padding=0).
    True color = out-1 (only valid where out>0)."""
    w = np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1)
    inits.append(numpy_helper.from_array(w, "cp1_w"))
    nodes.append(helper.make_node("Conv", ["input", "cp1_w"], ["gp_f"], kernel_shape=[1, 1]))
    nodes.append(helper.make_node("Cast", ["gp_f"], [out], to=TensorProto.UINT8))  # (1,1,30,30) uint8
    return out

def emit_from_plus1(nodes, inits, gp_4d):
    """gp_4d: uint8 (1,1,30,30) holding color+1 (padding=0).
    output[c] = (gp == c+1). Padding -> all false -> sentinel 10. No validity needed."""
    rng = np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1)
    inits.append(numpy_helper.from_array(rng, "rng1_10"))
    nodes.append(helper.make_node("Equal", [gp_4d, "rng1_10"], ["output"]))

def collapse_plus1_crop(nodes, inits, S, out="gp"):
    """Slice input to (1,10,S,S) first, then conv weights [1..10] -> color+1 (1,1,S,S).
    Smaller float intermediate (S*S*4 vs 3600). Output uint8 (1,1,S,S), padding=0."""
    w = np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1)
    inits.append(numpy_helper.from_array(w, "cp1c_w"))
    nodes.append(helper.make_node("Conv", ["input", "cp1c_w"], ["gpfull_f"], kernel_shape=[1, 1]))  # (1,1,30,30) 3600
    inits.append(numpy_helper.from_array(np.array([0,0],np.int64), "cr_s"))
    inits.append(numpy_helper.from_array(np.array([S,S],np.int64), "cr_e"))
    inits.append(numpy_helper.from_array(np.array([2,3],np.int64), "cr_ax"))
    nodes.append(helper.make_node("Slice",["gpfull_f","cr_s","cr_e","cr_ax"],["gpc_f"]))  # (1,1,S,S) float
    nodes.append(helper.make_node("Cast", ["gpc_f"], [out], to=TensorProto.UINT8))  # (1,1,S,S)
    return out

def emit_from_plus1_crop(nodes, inits, gp_crop, S):
    """gp_crop uint8 (1,1,S,S) color+1. Pad back to (1,1,30,30) with 0, then Equal range."""
    inits.append(numpy_helper.from_array(np.array([0,0,0,0,0,0,30-S,30-S],np.int64),"pad_amt"))
    inits.append(numpy_helper.from_array(np.uint8(0),"pad_val"))
    nodes.append(helper.make_node("Pad",[gp_crop,"pad_amt","pad_val"],["gp_full"]))  # (1,1,30,30)
    rng = np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1)
    inits.append(numpy_helper.from_array(rng, "rng1_10c"))
    nodes.append(helper.make_node("Equal", ["gp_full", "rng1_10c"], ["output"]))
