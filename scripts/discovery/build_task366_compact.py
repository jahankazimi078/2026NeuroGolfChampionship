#!/usr/bin/env python3
"""Small structural compactions for the proven task366 graph.

The base computes its final 15x17 uint8 label grid, reshapes it to
1x1x15x17, pads that to 1x1x30x30, and broadcasts against a
1x10x1x1 palette.  The leading singleton dimensions are unnecessary:
padding the 2-D label grid directly to 30x30 still broadcasts with the
palette to the required 1x10x30x30 output.  Removing the Reshape saves
one charged 255-byte intermediate and four Pad initializer elements.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "best_solution/runs/54559655/models/task366.onnx"
OUTDIR = ROOT / "data/processed/agent_task366_probe"
OUT = OUTDIR / "task366_compact.onnx"


def build() -> onnx.ModelProto:
    model = onnx.load(BASE)
    graph = model.graph

    nodes = []
    for node in graph.node:
        # Build the three 6x6 translated-coordinate meshes in int8, clip with
        # proven Max/Min|INT8, then flatten the bounded coordinates in uint8
        # (max flat index 254). Cast only the final 36 Gather indices to int32.
        # This replaces seven 144-byte int32 meshes per placement branch.
        outer_reshape_outputs = {
            "f_rs284", "f_rs285", "f_rs288", "f_rs289",
            "f_rs372", "f_rs373", "f_rs376", "f_rs377",
            "f_rs460", "f_rs461", "f_rs464", "f_rs465",
        }
        if node.output and node.output[0] in outer_reshape_outputs:
            assert node.op_type == "Reshape"
            narrow = f"{node.input[0]}_i8"
            nodes.append(helper.make_node("Cast", [node.input[0]], [narrow], to=TensorProto.INT8))
            rewritten = helper.make_node("Reshape", [narrow, node.input[1]], list(node.output))
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        clip_limits = {
            "f_clipr287": "f_i8_14", "f_clipc291": "f_i8_16",
            "f_clipr375": "f_i8_14", "f_clipc379": "f_i8_16",
            "f_clipr463": "f_i8_14", "f_clipc467": "f_i8_16",
        }
        if node.output and node.output[0] in clip_limits:
            assert node.op_type == "Clip"
            tmp = f"{node.output[0]}_lo"
            nodes.append(helper.make_node("Max", [node.input[0], "f_i8_0"], [tmp]))
            rewritten = helper.make_node("Min", [tmp, clip_limits[node.output[0]]], list(node.output))
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        row_mul_outputs = {"f_tfm292", "f_tfm380", "f_tfm468"}
        if node.output and node.output[0] in row_mul_outputs:
            assert node.op_type == "Mul"
            narrow = f"{node.input[0]}_u8"
            nodes.append(helper.make_node("Cast", [node.input[0]], [narrow], to=TensorProto.UINT8))
            rewritten = helper.make_node("Mul", [narrow, "f_u8_17"], list(node.output))
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        flat_add_outputs = {"f_tflat293", "f_tflat381", "f_tflat469"}
        if node.output and node.output[0] in flat_add_outputs:
            assert node.op_type == "Add"
            narrow = f"{node.input[1]}_u8"
            nodes.append(helper.make_node("Cast", [node.input[1]], [narrow], to=TensorProto.UINT8))
            rewritten = helper.make_node("Add", [node.input[0], narrow], list(node.output))
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        gather_index_inputs = {
            "f_vg295": "f_rs294", "f_vg383": "f_rs382", "f_vg471": "f_rs470"
        }
        if node.output and node.output[0] in gather_index_inputs:
            assert node.op_type == "Gather"
            idx = gather_index_inputs[node.output[0]]
            idx32 = f"{idx}_i32"
            nodes.append(helper.make_node("Cast", [idx], [idx32], to=TensorProto.INT32))
            rewritten = helper.make_node("Gather", [node.input[0], idx32], list(node.output))
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue

        # rGM/cGM are prefix masks. Their sums are the active H/W, but casting
        # the whole vectors to int32 just to sum costs 4B/cell. Appending one
        # false sentinel and taking ArgMin over uint8 finds the first inactive
        # coordinate (including the full-15/full-17 cases) more cheaply.
        if node.output and node.output[0] in {"f_hcI119", "f_wrI122"}:
            assert node.op_type == "Cast"
            stem = "h" if node.output[0] == "f_hcI119" else "w"
            nodes.append(
                helper.make_node(
                    "Concat", [node.input[0], "f_false1"], [f"f_{stem}sent"], axis=0
                )
            )
            nodes.append(
                helper.make_node(
                    "Cast", [f"f_{stem}sent"], list(node.output), to=TensorProto.UINT8
                )
            )
            continue
        if node.output and node.output[0] in {"f_H120", "f_W123"}:
            assert node.op_type == "ReduceSum"
            tmp = "f_H64" if node.output[0] == "f_H120" else "f_W64"
            nodes.append(helper.make_node("ArgMin", [node.input[0]], [tmp], axis=0))
            rewritten = helper.make_node(
                "Cast", [tmp], list(node.output), to=TensorProto.INT32
            )
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue

        # Each 6x6 template-match matrix was widened bool->int32 before a
        # ReduceMin. ReduceMin|UINT8 is proven and preserves the 0/1 values, so
        # keep this all-true reduction in one-byte tensors.
        if node.output and node.output[0] in {"f_mmu301", "f_mmu389", "f_mmu477"}:
            assert node.op_type == "Cast"
            rewritten = helper.make_node(
                "Cast", list(node.input), list(node.output), to=TensorProto.UINT8
            )
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        if node.output and node.output[0] in {"f_vmin302", "f_vmin390", "f_vmin478"}:
            assert node.op_type == "ReduceMin"
            nodes.append(node)
            continue

        # The 6x3 assignment mask only feeds a count and a TopK ordering.  Its
        # values are 0..6, exactly representable in float16, and TopK|FLOAT16
        # is already proven.  Keeping this short chain in fp16 halves it.
        if node.output and node.output[0] == "f_ksi226":
            assert node.op_type == "Cast"
            rewritten = helper.make_node(
                "Cast", list(node.input), list(node.output), to=TensorProto.FLOAT16
            )
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        if node.output and node.output[0] == "f_kk2229":
            assert node.op_type == "Where"
            rewritten = helper.make_node(
                "Where", [node.input[0], node.input[1], "f_neg1h"], list(node.output)
            )
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        # The three inferred placement rectangles are disjoint for the task366
        # work domain.  Therefore all three background gates can use the target
        # grid's original background mask; later stamps never need to observe
        # an earlier stamp.  This removes two full 15x17 Equal tensors.
        if node.output and node.output[0] in {
            "f_eqbg336",
            "f_eqbg424",
            "f_eqbg512",
        }:
            assert node.op_type == "Equal"
            continue
        if node.output and node.output[0] in {
            "f_stampc337",
            "f_stampc425",
            "f_stampc513",
        }:
            assert node.op_type == "And"
            # f_nseq243 is the already-computed target-background mask.  It can
            # also be true in padded cells when the target background is zero,
            # but every placement rectangle is independently bounded by H/W,
            # so those extra true cells can never enter a stamp.
            rewritten = helper.make_node(
                "And", [node.input[0], "f_nseq243"], list(node.output)
            )
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        if node.output and node.output[0] == "f_rs528":
            assert node.op_type == "Reshape"
            continue
        if node.output and node.output[0] == "f_padded530":
            assert node.op_type == "Pad"
            rewritten = helper.make_node(
                "Pad",
                ["f_out514", "f_pads529_2d", "f_tenu96"],
                ["f_padded530"],
                mode="constant",
            )
            if node.name:
                rewritten.name = node.name
            nodes.append(rewritten)
            continue
        nodes.append(node)

    inits = [
        i
        for i in graph.initializer
        if i.name not in {
            "f_i107",
            "f_pads529",
            "f_i32228",
            "f_i3291",
            "f_i3292",
        }
    ]
    inits.append(numpy_helper.from_array(np.asarray(-1, dtype=np.float16), "f_neg1h"))
    inits.append(
        numpy_helper.from_array(np.asarray([False], dtype=np.bool_), "f_false1")
    )
    inits.extend(
        [
            numpy_helper.from_array(np.asarray(0, dtype=np.int8), "f_i8_0"),
            numpy_helper.from_array(np.asarray(14, dtype=np.int8), "f_i8_14"),
            numpy_helper.from_array(np.asarray(16, dtype=np.int8), "f_i8_16"),
            numpy_helper.from_array(np.asarray(17, dtype=np.uint8), "f_u8_17"),
        ]
    )
    inits.append(
        numpy_helper.from_array(
            np.asarray([0, 0, 15, 13], dtype=np.int64), "f_pads529_2d"
        )
    )

    new_graph = helper.make_graph(
        nodes,
        graph.name,
        list(graph.input),
        list(graph.output),
        inits,
    )
    new_model = helper.make_model(new_graph, opset_imports=list(model.opset_import))
    new_model.ir_version = model.ir_version
    onnx.checker.check_model(new_model, full_check=True)
    return new_model


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUT)
    print(OUT)
