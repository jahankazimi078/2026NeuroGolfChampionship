#!/usr/bin/env python3
"""Task 044 minimal rebuild via fp16 retyping of the proven graph.

Rule (verified 266/266 in numpy): the grid contains 5-outlined boxes with an
interior 0-"hole" and several free colored shapes elsewhere. A free *fill* shape
is a color that forms exactly ONE connected component (decoy colors appear as
multiple scattered components and are left untouched). Each box hole is filled
with the color of the fill shape whose normalized footprint matches the hole;
that shape's original cells are cleared to 0. Boxes (the 5s) are unchanged.

The current best model (53590541, 475 nodes) already implements this exactly
via a border flood-fill (to find enclosed holes) plus per-color (area,height,
width) matching of source shapes against the hole's top/bottom halves. Its cost
is dominated by ~95 float32 (1,1,10,10) intermediate tensors. This rebuild keeps
that exact algorithm but retypes every float32 *intermediate* to float16
(halving each spatial tensor 400B->200B) while keeping the graph input float32
(the harness feeds float32) by inserting a Cast at the 11 channel-Slice
boundaries. Output stays bool/float and is FREE. Same algorithm => same exact
behaviour on the hidden examples; only dtype/cost changes.
"""
import sys
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
SRC = f"{ROOT}/best_solution/runs/53590541/models/task044.onnx"
OUT = f"{ROOT}/data/processed/rebuild_w4/task044.onnx"
TASK = 44

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16


def build():
    m = onnx.load(SRC)
    g = m.graph

    # 1) Convert all float32 initializers to float16.
    new_inits = []
    for ini in g.initializer:
        if ini.data_type == F32:
            arr = numpy_helper.to_array(ini).astype("float16")
            new_inits.append(numpy_helper.from_array(arr, ini.name))
        else:
            new_inits.append(ini)
    del g.initializer[:]
    g.initializer.extend(new_inits)

    # 2) Retarget every Cast(to=FLOAT) -> Cast(to=FLOAT16).
    for n in g.node:
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == F32:
                    a.i = F16

    # 3) The graph input is fed as float32 by the harness; keep it float32.
    #    Insert a Cast right after each Slice-on-input so downstream is fp16.
    in_name = g.input[0].name
    slice_outs = []
    for n in g.node:
        if n.op_type == "Slice" and n.input and n.input[0] == in_name:
            slice_outs.append(n.output[0])

    # Rename each slice output to <out>_f32 and insert Cast -> <out> (fp16)
    # immediately after the producing Slice node to keep topological order.
    old_nodes = list(g.node)
    del g.node[:]
    for n in old_nodes:
        if n.op_type == "Slice" and n.input[0] == in_name:
            so = n.output[0]
            f32_name = so + "_f32"
            n.output[0] = f32_name
            g.node.append(n)
            g.node.append(
                helper.make_node("Cast", [f32_name], [so], to=F16))
        else:
            g.node.append(n)

    # 4) Output is FREE (harness thresholds >0); declare it fp16 to match the
    #    now-fp16 Pad output.
    g.output[0].type.tensor_type.elem_type = F16

    # 5) Clear stale value_info (let shape inference recompute fp16 types).
    del g.value_info[:]

    onnx.checker.check_model(m, full_check=True)
    m2 = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.save(m2, OUT)
    return m2


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    base_w, base_mem, base_p, base_pts = score_model(SRC, TASK)
    print(f"NEW  wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    print(f"BASE wrong={base_w} mem={base_mem} params={base_p} "
          f"cost={base_mem + base_p} points={round(base_pts,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
