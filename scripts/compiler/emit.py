#!/usr/bin/env python
"""Minimal ONNX emission helpers for the re-derivation factory.

Thin conveniences over onnx.helper so builders describe a graph as (nodes, inits,
value_infos) and get a checked, shape-inferred, statically-valid model saved to disk.
The builder run IS the local validation — emit() runs onnx.checker(full_check) and
strict shape inference and REFUSES Constant nodes, dynamic dims, and >1 in/out, which
are the score-zero traps (see scripts/discovery/KIT.md).
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto as T

_NP2T = {
    np.dtype("float32"): T.FLOAT, np.dtype("float16"): T.FLOAT16,
    np.dtype("int64"): T.INT64, np.dtype("int32"): T.INT32, np.dtype("int16"): T.INT16,
    np.dtype("int8"): T.INT8, np.dtype("uint8"): T.UINT8, np.dtype("bool"): T.BOOL,
    np.dtype("uint32"): T.UINT32, np.dtype("uint64"): T.UINT64,
}
ITEMSIZE = {  # bytes per element by TensorProto dtype — the memory cost multiplier
    T.FLOAT: 4, T.FLOAT16: 2, T.INT64: 8, T.INT32: 4, T.INT16: 2, T.INT8: 1,
    T.UINT8: 1, T.BOOL: 1, T.UINT16: 2, T.UINT32: 4, T.UINT64: 8, T.DOUBLE: 8,
}


def init(name, arr):
    """np array -> initializer tensor (params = element count, memory = 0)."""
    arr = np.asarray(arr)
    return helper.make_tensor(name, _NP2T[arr.dtype], list(arr.shape), arr.flatten().tolist())


def vi(name, dtype, shape):
    """value_info for an intermediate. dtype is a TensorProto enum or np dtype."""
    if isinstance(dtype, np.dtype):
        dtype = _NP2T[dtype]
    return helper.make_tensor_value_info(name, dtype, list(shape))


def tensor_bytes(dtype, shape):
    """Memory bytes an intermediate of this dtype+shape would cost (0 if named input/output)."""
    if isinstance(dtype, np.dtype):
        dtype = _NP2T[dtype]
    n = 1
    for d in shape:
        n *= int(d)
    return n * ITEMSIZE[dtype]


def emit(nodes, inits, value_infos, out_path, opset=10, ir_version=7,
         in_shape=(1, 10, 30, 30), out_shape=(1, 10, 30, 30), out_dtype=T.FLOAT):
    """Assemble, check, strict-shape-infer, and save. Raises on any score-zero trap.

    - Refuses Constant nodes (double-pay params+memory; use init()).
    - input is 'input' (1,10,30,30) FLOAT; the last node output MUST be 'output'.
    - out_dtype is free (output tensor is not charged) — default FLOAT; bool/uint8 fine.
    """
    for n in nodes:
        if n.op_type == "Constant":
            raise ValueError(f"Constant node '{n.name or n.output[0]}' double-pays params+memory; "
                             "put the value in an initializer via init() instead.")
    if not any("output" in list(n.output) for n in nodes):
        raise ValueError("no node writes to 'output' — the last node output name must be 'output'")
    g = helper.make_graph(
        nodes, os.path.splitext(os.path.basename(out_path))[0],
        [helper.make_tensor_value_info("input", T.FLOAT, list(in_shape))],
        [helper.make_tensor_value_info("output", out_dtype, list(out_shape))],
        inits, value_info=value_infos,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = ir_version
    onnx.checker.check_model(m, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    # verify every node output has a static shape (catches dynamic-dim score-zero traps early)
    known = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.output)}
    for nd in inferred.graph.node:
        for o in nd.output:
            if not o or o == "output":
                continue
            v = known.get(o)
            if v is None or not v.type.tensor_type.HasField("shape"):
                raise ValueError(f"node output '{o}' has no statically-inferable shape (score-zero trap)")
            for d in v.type.tensor_type.shape.dim:
                if d.HasField("dim_param") or not d.HasField("dim_value") or d.dim_value <= 0:
                    raise ValueError(f"node output '{o}' has a non-static dim (score-zero trap)")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    onnx.save(m, out_path)
    return out_path
