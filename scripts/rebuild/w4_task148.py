#!/usr/bin/env python3
"""Task 148 minimal rebuild: two edge walls (columns of 2) + interior 8 markers.

Rule (verified 266/266 in numpy):
  The grid has exactly two vertical walls (runs of color-2), one at the left
  edge and one at the right edge, of EQUAL length. Interior cells of color 8
  are markers; every marker lies in a row of exactly ONE wall's band -- that
  wall is the SOURCE, the other is the TARGET (always the opposite edge).

  * SOURCE rays: for each marker at (r,c) draw a horizontal segment between the
    marker and the source wall in that row -> the marker cell becomes 4 (tip),
    the cells strictly between marker and wall become 8, the wall stays 2.
  * TARGET fills: both walls have equal length, so a marker at rank k within the
    source band selects rank k within the target band; each selected target row
    is filled completely with 8 across the whole grid (the target wall cell stays
    2). No 4 on the target side.

  Rank alignment is done with CumSum over rows (rank = prefix count - 1) and a
  rank one-hot (K=30), so the data-dependent vertical offset between the two
  bands never has to be computed explicitly.

Everything runs on a (1,1,24,12) crop (the max grid bounds across all examples)
in bool / uint8, with int32 only for the two CumSums. A uint8 label map M of
output colors (0/2/4/8, 255 outside the real grid) is padded back to (1,1,30,30)
and one-hotted by Equal(M, range(10)) -> (1,10,30,30) bool output (output FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task148.onnx"
TASK = 148


def build():
    init = [
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(np.array([3], np.int64), "i3"),
        numpy_helper.from_array(np.array([8], np.int64), "i8"),
        numpy_helper.from_array(np.array([9], np.int64), "i9"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(np.array(2, np.int64), "axR"),
        numpy_helper.from_array(np.array(3, np.int64), "axC"),
        # combined channel+spatial crop: pick one channel, rows[0:24], cols[0:12]
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "cs0"),  # starts ch/row/col
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "caxes3"),
        numpy_helper.from_array(np.array([1, 24, 12], np.int64), "ce0"),  # ch0
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "cs2"),
        numpy_helper.from_array(np.array([3, 24, 12], np.int64), "ce2"),  # ch up to 3
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "cs2b"),
        numpy_helper.from_array(np.array([8, 0, 0], np.int64), "cs8"),
        numpy_helper.from_array(np.array([9, 24, 12], np.int64), "ce8"),
        # pad label map (1,1,24,12) -> (1,1,30,30) with sentinel
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 6, 18], np.int64), "pads"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(0, np.int32), "lz"),
        numpy_helper.from_array(np.array(2, np.int32), "i2int"),
        numpy_helper.from_array(np.array(1, np.int32), "lone"),
        numpy_helper.from_array(np.array(2, np.uint8), "c2"),
        numpy_helper.from_array(np.array(4, np.uint8), "c4"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(0, np.uint8), "uz"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        # rank one-hot axis K along the CHANNEL axis (1,K,1,1).
        # Wall bands are <=6 tall across all arc-gen, so in-band ranks are 0..5;
        # K=8 gives margin for the same hidden distribution.
        numpy_helper.from_array(
            np.arange(8, dtype=np.int32).reshape(1, 8, 1, 1), "krng"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "orng"),
    ]
    n = []
    # ---- channel+spatial crops to (1,1,24,12) fp32 (the only fp32 tensors) ----
    n.append(helper.make_node("Slice", ["input", "cs2b", "ce2", "caxes3"], ["ch2f"]))
    n.append(helper.make_node("Slice", ["input", "cs8", "ce8", "caxes3"], ["ch8f"]))
    n.append(helper.make_node("Slice", ["input", "cs0", "ce0", "caxes3"], ["ch0f"]))
    n.append(helper.make_node("Greater", ["ch2f", "zero"], ["wall"]))
    n.append(helper.make_node("Greater", ["ch8f", "zero"], ["mark"]))
    n.append(helper.make_node("Greater", ["ch0f", "zero"], ["bg"]))
    # present = inside real grid = bg | wall | mark (inputs use only colors 0/2/8)
    n.append(helper.make_node("Or", ["bg", "wall"], ["p0"]))
    n.append(helper.make_node("Or", ["p0", "mark"], ["present"]))

    # markrow (1,1,24,1): any marker in row (reduce the fp32 channel directly)
    n.append(helper.make_node("ReduceMax", ["ch8f"], ["markrowF"], axes=[3], keepdims=1))
    n.append(helper.make_node("Greater", ["markrowF", "zero"], ["markrow"]))
    # sflag (1,1,1,30): source columns = wall cols sharing a row with a marker
    n.append(helper.make_node("And", ["wall", "markrow"], ["wm"]))
    n.append(helper.make_node("Cast", ["wm"], ["wmI"], to=TensorProto.UINT8))
    n.append(helper.make_node("ReduceMax", ["wmI"], ["sflagI"], axes=[2], keepdims=1))
    n.append(helper.make_node("Greater", ["sflagI", "uz"], ["sflag"]))
    n.append(helper.make_node("And", ["wall", "sflag"], ["src_wall"]))
    n.append(helper.make_node("Not", ["sflag"], ["nsflag"]))
    n.append(helper.make_node("And", ["wall", "nsflag"], ["tgt_wall"]))

    # ---- SOURCE rays ----
    n.append(helper.make_node("And", ["src_wall", "markrow"], ["swmr"]))
    n.append(helper.make_node("Or", ["mark", "swmr"], ["endp"]))
    # Each marker row has exactly TWO endpoints (the marker + the source wall),
    # so a single forward CumSum suffices: span = cells with cpre>=1 AND
    # (cpre<=1 OR endp). cpre==2 only at/after the right endpoint; the right
    # endpoint keeps endp=1 so it is kept, cells past it (cpre==2, endp=0) drop.
    # cells strictly between endpoints get 8: cpre>=1 AND cpre<=1 AND not endpoint
    # AND in a marker row (cpre==1 spans left-endpoint..just-before-right-endpoint).
    n.append(helper.make_node("Cast", ["endp"], ["endpI"], to=TensorProto.INT32))
    n.append(helper.make_node("CumSum", ["endpI", "axC"], ["cpre"]))
    n.append(helper.make_node("Greater", ["cpre", "lz"], ["cpreb"]))     # cpre>=1
    n.append(helper.make_node("Less", ["cpre", "i2int"], ["le1"]))       # cpre<=1
    n.append(helper.make_node("Not", ["endp"], ["nendp"]))
    n.append(helper.make_node("And", ["cpreb", "le1"], ["sa"]))
    n.append(helper.make_node("And", ["sa", "nendp"], ["sb2"]))
    n.append(helper.make_node("And", ["sb2", "markrow"], ["src8"]))

    # ---- TARGET fills via rank alignment ----
    n.append(helper.make_node("Cast", ["tgt_wall"], ["tgtwU"], to=TensorProto.UINT8))
    n.append(helper.make_node("Cast", ["src_wall"], ["srcwU"], to=TensorProto.UINT8))
    n.append(helper.make_node("ReduceMax", ["tgtwU"], ["tbU"], axes=[3], keepdims=1))
    n.append(helper.make_node("ReduceMax", ["srcwU"], ["sbU"], axes=[3], keepdims=1))
    n.append(helper.make_node("Greater", ["tbU", "uz"], ["tb"]))
    n.append(helper.make_node("Greater", ["sbU", "uz"], ["sb"]))
    n.append(helper.make_node("Cast", ["tbU"], ["tbI"], to=TensorProto.INT32))
    n.append(helper.make_node("Cast", ["sbU"], ["sbI"], to=TensorProto.INT32))
    n.append(helper.make_node("CumSum", ["tbI", "axR"], ["tcum"]))
    n.append(helper.make_node("CumSum", ["sbI", "axR"], ["scum"]))
    n.append(helper.make_node("Sub", ["tcum", "lone"], ["rank_t"]))
    n.append(helper.make_node("Sub", ["scum", "lone"], ["rank_s"]))
    n.append(helper.make_node("And", ["markrow", "sb"], ["sm"]))
    # rank one-hot over K=24 ranks on CHANNEL axis: (1,1,24,1)==(1,24,1,1)->(1,24,24,1)
    n.append(helper.make_node("Equal", ["rank_s", "krng"], ["ohs_eq"]))
    n.append(helper.make_node("And", ["ohs_eq", "sm"], ["ohs"]))
    n.append(helper.make_node("Cast", ["ohs"], ["ohsU"], to=TensorProto.UINT8))
    # reduce over rows (axis 2) -> (1,24,1,1) markers present per rank-channel
    n.append(helper.make_node("ReduceMax", ["ohsU"], ["smbyrankU"], axes=[2], keepdims=1))
    n.append(helper.make_node("Greater", ["smbyrankU", "uz"], ["smbyrank"]))
    n.append(helper.make_node("Equal", ["rank_t", "krng"], ["oht"]))     # (1,24,24,1)
    n.append(helper.make_node("And", ["oht", "smbyrank"], ["tmatch"]))   # (1,24,24,1)
    n.append(helper.make_node("Cast", ["tmatch"], ["tmatchU"], to=TensorProto.UINT8))
    # reduce over rank-channel (axis 1) -> (1,1,24,1) fill per row
    n.append(helper.make_node("ReduceMax", ["tmatchU"], ["tf0U"], axes=[1], keepdims=1))
    n.append(helper.make_node("Greater", ["tf0U", "uz"], ["tf0"]))
    n.append(helper.make_node("And", ["tf0", "tb"], ["tf"]))
    n.append(helper.make_node("Not", ["tgt_wall"], ["ntgtw"]))
    n.append(helper.make_node("And", ["tf", "present"], ["tfp"]))
    n.append(helper.make_node("And", ["tfp", "ntgtw"], ["tfill"]))

    # ---- assemble label map M (1,1,30,30) int64 ----
    n.append(helper.make_node("Or", ["src8", "tfill"], ["eight"]))
    n.append(helper.make_node("Where", ["eight", "c8", "u0"], ["m1"]))
    n.append(helper.make_node("Where", ["mark", "c4", "m1"], ["m2"]))
    n.append(helper.make_node("Where", ["wall", "c2", "m2"], ["m3"]))
    n.append(helper.make_node("Where", ["present", "m3", "sent"], ["M"]))
    # pad the (1,1,24,12) label map out to (1,1,30,30) with sentinel 255
    n.append(helper.make_node("Pad", ["M", "pads", "sent"], ["Mfull"], mode="constant"))
    n.append(helper.make_node("Equal", ["Mfull", "orng"], ["output"]))

    graph = helper.make_graph(
        n, "t148_walls_rays_targetfill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
