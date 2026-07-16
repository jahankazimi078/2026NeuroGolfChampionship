import onnx
from onnx import helper, TensorProto as T

SRC = "data/processed/harvest_20260630/merge_v3/models/task324.onnx"
OUT = "data/processed/iter_golf_B/models/task324.onnx"

m = onnx.load(SRC)
g = m.graph

# --- remove the plus-kernel QLinearConv line-detector and its Greater ---
# line_score = QLinearConv(rare_any_u8, plus_kernel...)   (cross-sum of non-major colors)
# line_any   = Greater(line_score, 0)
# Replace with a RULER: nonzero mask -> ReduceMax over rows/cols -> Or (same-row OR same-col).
# Equivalent because rare_any_u8 values are all >= 0, so sum>0 iff any elem>0.
new_nodes = []
for n in g.node:
    if n.op_type == "QLinearConv" and "line_score" in n.output:
        # insert replacement here (rare_any_u8 already produced upstream)
        new_nodes.append(helper.make_node("Greater", ["rare_any_u8", "zero_u8"], ["rare_nz"]))
        new_nodes.append(helper.make_node("ReduceMax", ["rare_nz", "reduce_w_axis"], ["ln_row"], keepdims=1))
        new_nodes.append(helper.make_node("ReduceMax", ["rare_nz", "reduce_h_axis"], ["ln_col"], keepdims=1))
        new_nodes.append(helper.make_node("Or", ["ln_row", "ln_col"], ["line_any"]))
        continue
    if n.op_type == "Greater" and list(n.input) == ["line_score", "zero_u8"]:
        continue  # old line_any producer, now superseded
    new_nodes.append(n)

del g.node[:]
g.node.extend(new_nodes)

# --- drop now-unused initializers: x_kernel (1521 params), one_f32 ---
keep = [i for i in g.initializer if i.name not in ("x_kernel", "one_f32")]
del g.initializer[:]
g.initializer.extend(keep)

# --- refresh value_info: drop line_score's, add new ones ---
vis = [v for v in g.value_info if v.name not in ("line_score", "line_any")]
vis.append(helper.make_tensor_value_info("rare_nz", T.BOOL, [1, 1, 20, 20]))
vis.append(helper.make_tensor_value_info("ln_row", T.BOOL, [1, 1, 20, 1]))
vis.append(helper.make_tensor_value_info("ln_col", T.BOOL, [1, 1, 1, 20]))
vis.append(helper.make_tensor_value_info("line_any", T.BOOL, [1, 1, 20, 20]))
del g.value_info[:]
g.value_info.extend(vis)

onnx.save(m, OUT)
print("saved", OUT)
# sanity: strict shape inference
onnx.shape_inference.infer_shapes(onnx.load(OUT), strict_mode=True)
print("shape inference ok")
