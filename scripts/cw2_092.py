import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

OUT = (str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/processed/campaign_w2_B/models/task092.onnx')

# Projection-based task092 model. Shrink vs the original (mem 20110) by computing the
# per-color column/row presence as (10,30) directly via ReduceMax over axes {batch,height}
# / {batch,width}, eliminating the (1,10,30) `cp1`/`rp1` intermediates and the Reshape.
nodes = []
inits = []
def add_init(name, arr):
    inits.append(numpy_helper.from_array(arr, name))

add_init("two16", np.array([2.], np.float16))
add_init("zero", np.array([0.], np.float16))
add_init("sent", np.array(99., np.float16))
add_init("cv", np.arange(10, dtype=np.float16).reshape(10, 1))
add_init("U", np.triu(np.ones((30, 30), np.float16)))
add_init("L", np.tril(np.ones((30, 30), np.float16)))
add_init("ax1", np.array([1], np.int64))
add_init("rng", np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1))

N = nodes.append
mk = helper.make_node
# per-color column presence (10,30): reduce batch+height ; row presence: reduce batch+width
N(mk("ReduceMax", ["input"], ["colproj32"], axes=[0, 2], keepdims=0))
N(mk("ReduceMax", ["input"], ["rowproj32"], axes=[0, 3], keepdims=0))
N(mk("Cast", ["colproj32"], ["cp"], to=TensorProto.FLOAT16))
N(mk("Cast", ["rowproj32"], ["rp"], to=TensorProto.FLOAT16))
# pair detection
N(mk("ReduceSum", ["cp", "ax1"], ["ncol"], keepdims=1))
N(mk("ReduceSum", ["rp", "ax1"], ["nrow"], keepdims=1))
N(mk("Equal", ["ncol", "two16"], ["hpairb"]))
N(mk("Equal", ["nrow", "two16"], ["vpairb"]))
N(mk("Cast", ["hpairb"], ["hpair"], to=TensorProto.FLOAT16))
N(mk("Cast", ["vpairb"], ["vpair"], to=TensorProto.FLOAT16))
# between segments per color
N(mk("MatMul", ["cp", "U"], ["cpre"]))
N(mk("MatMul", ["cp", "L"], ["csuf"]))
N(mk("Min", ["cpre", "csuf"], ["CB"]))
N(mk("MatMul", ["rp", "U"], ["rpre"]))
N(mk("MatMul", ["rp", "L"], ["rsuf"]))
N(mk("Min", ["rpre", "rsuf"], ["RB"]))
# horizontal line grid
N(mk("Mul", ["rp", "hpair"], ["hrow"]))
N(mk("Mul", ["hrow", "cv"], ["P"]))
N(mk("Gemm", ["P", "CB"], ["Hln"], transA=1))
# vertical line grid
N(mk("Mul", ["cp", "vpair"], ["vcol"]))
N(mk("Mul", ["vcol", "cv"], ["Q"]))
N(mk("Gemm", ["RB", "Q"], ["Vln"], transA=1))
# in-grid mask
N(mk("ReduceMax", ["rp"], ["rowin"], axes=[0], keepdims=1))
N(mk("ReduceMax", ["cp"], ["colin"], axes=[0], keepdims=1))
N(mk("Greater", ["rowin", "zero"], ["rowp"]))
N(mk("Greater", ["colin", "zero"], ["colp"]))
N(mk("Transpose", ["rowp"], ["rowpT"], perm=[1, 0]))
N(mk("And", ["rowpT", "colp"], ["gridpos"]))
# merge (vertical overwrites horizontal) then in-grid mask, then one-hot
N(mk("Equal", ["Vln", "zero"], ["Vz"]))
N(mk("Where", ["Vz", "Hln", "Vln"], ["merged"]))
N(mk("Where", ["gridpos", "merged", "sent"], ["oidx"]))
N(mk("Equal", ["oidx", "rng"], ["output"]))

graph = helper.make_graph(
    nodes, "task092",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
    inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
model.ir_version = 7
onnx.save(model, OUT)
print("saved", OUT)
