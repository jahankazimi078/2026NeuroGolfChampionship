"""Re-derive task 284 cheaper: downcast the int64 position-index chain to int32.

The franksunp base is an optimal parametric shape-scatterer. Its dominant cost is the
ScatterND `indices` tensor int64[56,4]=1792B, which is a HARD FLOOR (ScatterND mandates
int64 indices per the ONNX spec; onnxruntime rejects int32). All alternative output
assemblies (OneHot from an index grid, full-grid Where) require a (1,1,30,30)-or-larger
intermediate (>=900B uint8, but reaching it from the f32 one-hot costs a >=3600B f32 or
>=7200B int64 step) that exceeds 1792B -> strictly worse.

The only safe reduction: the bounding-box position chain
(row_first/last, col_first/last and the derived start/end/stop scalars + start/end [2]-vecs)
is int64 but only feeds Slice (accepts int32) and Cast->int8 (accepts int32). Casting that
chain int64->int32 halves those ~20 small tensors (~96B). Values are grid coords in [0,30),
so int32 arithmetic is bit-identical to int64 (no wrap) -> robustly equivalent.
"""
import os
import onnx
from onnx import helper, numpy_helper, TensorProto as T

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "best_solution/runs/54006861/models/task284.onnx")
OUT = os.path.join(ROOT, "data/processed/disco_w5/models/task284.onnx")

m = onnx.load(BASE)
g = m.graph

# Tensors to convert from int64 -> int32 (the bounding-box position chain).
I32 = {
    "row_first", "row_last", "col_first", "col_last",
    "color1_row_end", "color1_col_end", "color2_row_end", "color2_col_end",
    "color1_row_start", "color1_col_start", "color1_row_stop", "color1_col_stop",
    "color2_row_start", "color2_col_start", "color2_row_stop", "color2_col_stop",
    "color1_starts", "color1_ends", "color2_starts", "color2_ends",
}

# New int32 initializers needed by the converted chain.
one_i32 = numpy_helper.from_array(
    __import__("numpy").array(1, dtype="int32"), name="one_i32")
slice_axes_hw_i32 = numpy_helper.from_array(
    __import__("numpy").array([2, 3], dtype="int32"), name="slice_axes_hw_i32")

new_nodes = []
for n in g.node:
    nt = helper.make_node(n.op_type, list(n.input), list(n.output), name=n.name)
    nt.attribute.extend(n.attribute)

    # The four Squeeze nodes produce row/col first/last: insert int32 by casting the
    # int64 raw BEFORE squeeze would change shape handling; simplest is to keep Squeeze
    # int64 then add a Cast. But Squeeze output name is what downstream consumes. So:
    # rename Squeeze output to *_i64 and add Cast -> original name (int32).
    out0 = n.output[0] if n.output else None
    if n.op_type == "Squeeze" and out0 in ("row_first", "row_last", "col_first", "col_last"):
        i64name = out0 + "_i64"
        nt.output[0] = i64name
        new_nodes.append(nt)
        new_nodes.append(helper.make_node("Cast", [i64name], [out0], to=T.INT32,
                                           name="cast_" + out0))
        continue

    # Rewire int64->int32 initializer refs in the converted chain.
    for k, inp in enumerate(nt.input):
        if inp == "one_i64" and out0 in ("color1_row_end", "color1_col_end",
                                         "color2_row_end", "color2_col_end"):
            nt.input[k] = "one_i32"
        if inp == "slice_axes_hw" and n.op_type == "Slice":
            nt.input[k] = "slice_axes_hw_i32"
    new_nodes.append(nt)

# Replace graph nodes.
del g.node[:]
g.node.extend(new_nodes)

# Add new initializers.
g.initializer.append(one_i32)
g.initializer.append(slice_axes_hw_i32)

# Prune initializers that the rewrite left unused (the original int64 one_i64 /
# slice_axes_hw), so their params don't keep counting against cost.
_used = set()
for _n in g.node:
    for _i in _n.input:
        _used.add(_i)
_keep = [init for init in g.initializer if init.name in _used]
del g.initializer[:]
g.initializer.extend(_keep)

# Update value_info dtypes for converted tensors to int32 (keep shapes).
for vi in g.value_info:
    if vi.name in I32:
        vi.type.tensor_type.elem_type = T.INT32

# Re-run shape inference to refresh value_info and verify static shapes.
from onnx import shape_inference
m = onnx.helper.make_model(g, opset_imports=list(m.opset_import))
m.ir_version = 10
m = shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
onnx.save(m, OUT)
print("saved", OUT)
