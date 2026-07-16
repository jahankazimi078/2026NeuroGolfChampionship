#!/usr/bin/env python3
"""Compact sparse channel assembly into a unit-scale QLinearConv renderer."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "best_solution/runs/54664094/models"
OUT = ROOT / "data/processed/swarm_qlinear_renderer_sweep_20260713/models"
TASKS = (23, 30, 274, 334)


def info_map(model: onnx.ModelProto) -> dict[str, tuple[int, list[int]]]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    ans = {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        tt = value.type.tensor_type
        ans[value.name] = (tt.elem_type, [d.dim_value for d in tt.shape.dim])
    return ans


def structural_zero(name: str, producers: dict[str, onnx.NodeProto], inits: dict[str, np.ndarray]) -> bool:
    if name in inits:
        return bool(np.all(inits[name] == 0))
    node = producers.get(name)
    if node is None:
        return False
    if node.op_type == "Sub" and len(node.input) == 2 and node.input[0] == node.input[1]:
        return True
    if node.op_type == "And" and len(node.input) == 2:
        a, b = node.input
        pa, pb = producers.get(a), producers.get(b)
        return bool((pa and pa.op_type == "Not" and pa.input[0] == b) or
                    (pb and pb.op_type == "Not" and pb.input[0] == a))
    return False


def prune(model: onnx.ModelProto) -> None:
    graph = model.graph
    needed = {x.name for x in graph.output}
    kept = []
    for node in reversed(graph.node):
        if any(o in needed for o in node.output if o):
            kept.append(node)
            needed.update(x for x in node.input if x)
    kept.reverse()
    del graph.node[:]
    graph.node.extend(kept)
    dense = [x for x in graph.initializer if x.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(dense)
    del graph.value_info[:]


def convert(task: int) -> Path:
    model = onnx.load(PARENT / f"task{task:03d}.onnx")
    graph = model.graph
    info = info_map(model)
    producers = {o: n for n in graph.node for o in n.output if o}
    arrays = {x.name: numpy_helper.to_array(x) for x in graph.initializer}
    pad = graph.node[-1]
    concat = producers.get(pad.input[0]) if pad.op_type == "Pad" else None
    if concat is None or concat.op_type != "Concat":
        raise ValueError(f"task{task:03d}: tail is not Concat->Pad")
    axis = next(helper.get_attribute_value(a) for a in concat.attribute if a.name == "axis")
    if axis != 1:
        raise ValueError(f"task{task:03d}: channel concat axis={axis}")

    live: list[str] = []
    channels: list[int] = []
    channel_cursor = 0
    for name in concat.input:
        if name in info:
            dtype, shape = info[name]
        elif name in arrays:
            shape = list(arrays[name].shape)
            dtype = numpy_helper.from_array(arrays[name]).data_type
        else:
            raise ValueError(f"task{task:03d}: missing shape for {name}")
        count = shape[1]
        if not structural_zero(name, producers, arrays):
            live.append(name)
            channels.extend(range(channel_cursor, channel_cursor + count))
        channel_cursor += count
    if len(channels) >= channel_cursor:
        raise ValueError(f"task{task:03d}: no removable zero channels")
    _, out_shape = info[concat.output[0]]
    height, width = out_shape[2:]

    # Fold a disjoint categorical background path into signed renderer weights:
    #   bg = inside - Max(c1, c2, ...)
    # becomes output0 = inside - c1 - c2 - ... .  The task030 color planes are
    # mutually exclusive, so Max equals their sum exactly.
    signed_background = False
    background_broadcast: tuple[str, int, int] | None = None
    background = producers.get(live[0]) if live else None
    foreground = producers.get(background.input[1]) if background and background.op_type == "Sub" else None
    if (background and foreground and foreground.op_type == "Max"
            and set(foreground.input) == set(live[1:])):
        source = background.input[0]
        source_shape = info[source][1]
        target_shape = info[live[1]][1]
        if source_shape != target_shape:
            if source_shape[:3] != target_shape[:3] or source_shape[3] != 1:
                raise ValueError(f"task{task:03d}: unsupported background broadcast {source_shape}->{target_shape}")
            background_broadcast = (source, 3, target_shape[3])
            source = "sweep_renderer_inside"
        live[0] = source
        signed_background = True

    nodes = [copy.deepcopy(n) for n in graph.node if n is not concat and n is not pad]
    if background_broadcast:
        source, axis, repeats = background_broadcast
        nodes.append(helper.make_node("Concat", [source] * repeats, [live[0]], axis=axis))
    live_name = "sweep_renderer_live"
    nodes.append(helper.make_node("Concat", live, [live_name], axis=1))
    input_name = live_name
    dtype = info[live[1] if signed_background else live[0]][0]
    use_conv_integer = False
    if dtype == TensorProto.BOOL:
        input_name = "sweep_renderer_u8"
        nodes.append(helper.make_node("Cast", [live_name], [input_name], to=TensorProto.UINT8))
        xzero = np.array(0, np.uint8)
    elif dtype == TensorProto.UINT8:
        xzero = np.array(0, np.uint8)
    elif dtype == TensorProto.INT8:
        # ORT does not implement the INT8-input/UINT8-output QLinearConv used
        # by task030. ConvInteger accepts the same binary INT8 planes and its
        # INT32 graph output is threshold-equivalent without a dense cast.
        use_conv_integer = True
        xzero = np.array(0, np.int8)
    else:
        raise ValueError(f"task{task:03d}: unsupported renderer dtype {dtype}")

    prefix = "sweep_render"
    weight = np.zeros((10, len(channels), 1, 1), np.int8)
    for source, destination in enumerate(channels):
        weight[destination, source, 0, 0] = 1
    if signed_background:
        for source in range(1, len(channels)):
            weight[0, source, 0, 0] = -1
    if use_conv_integer:
        extra = [
            numpy_helper.from_array(weight, f"{prefix}_w"),
            numpy_helper.from_array(xzero, f"{prefix}_xz"),
            numpy_helper.from_array(np.array(0, np.int8), f"{prefix}_wz"),
        ]
        nodes.append(helper.make_node(
            "ConvInteger",
            [input_name, f"{prefix}_w", f"{prefix}_xz", f"{prefix}_wz"],
            ["output"], kernel_shape=[1, 1], pads=[0, 0, 30 - height, 30 - width]))
        output_dtype = TensorProto.INT32
    else:
        extra = [
            numpy_helper.from_array(weight, f"{prefix}_w"),
            numpy_helper.from_array(np.array(1.0, np.float32), f"{prefix}_xs"),
            numpy_helper.from_array(xzero, f"{prefix}_xz"),
            numpy_helper.from_array(np.array(1.0, np.float32), f"{prefix}_ws"),
            numpy_helper.from_array(np.array(0, np.int8), f"{prefix}_wz"),
            numpy_helper.from_array(np.array(1.0, np.float32), f"{prefix}_ys"),
            numpy_helper.from_array(np.array(0, np.uint8), f"{prefix}_yz"),
        ]
        nodes.append(helper.make_node(
            "QLinearConv",
            [input_name, f"{prefix}_xs", f"{prefix}_xz", f"{prefix}_w",
             f"{prefix}_ws", f"{prefix}_wz", f"{prefix}_ys", f"{prefix}_yz"],
            ["output"], kernel_shape=[1, 1], pads=[0, 0, 30 - height, 30 - width]))
        output_dtype = TensorProto.UINT8

    del graph.node[:]
    graph.node.extend(nodes)
    graph.initializer.extend(extra)
    del graph.output[:]
    graph.output.extend([helper.make_tensor_value_info("output", output_dtype, [1, 10, 30, 30])])
    prune(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"task{task:03d}.onnx"
    onnx.save(model, path)
    print(f"task{task:03d}: kept channels {channels}; {channel_cursor}->{len(channels)}; {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, nargs="*", default=list(TASKS))
    args = parser.parse_args()
    for task in args.tasks:
        convert(task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
