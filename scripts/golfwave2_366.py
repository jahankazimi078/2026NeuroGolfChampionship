"""Golf task366: five `Cast(bool[1,255] -> f16)` feed TopK (each 510B f16). The bool
values are 0/1, so cast to uint8 instead (255B each). The dtype flip propagates through
TopK values / ReduceMin / ReduceSum / Reshape (all 0..8 integer counts -> fit uint8),
ending at `Greater(., zero)` (rewire the f16 zero to the existing uint8 zero; ">0" is
identical) and `Cast(.-> int64)` (uint8 input is fine). 17 intermediates drop f16->uint8."""
import onnx, numpy as np
from onnx import helper as h, numpy_helper as nh, TensorProto as TP
ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[1])
BASE = ROOT + '/data/processed/golf_safe4/models/task366.onnx'
OUT = ROOT + '/data/processed/golfwave2/task366.onnx'

# ReduceSum rejects 8-bit ints in this opset, so the k*_anchor casts (which feed ReduceSum)
# must stay f16. Only flip the casts whose TopK-value chain hits Greater/ReduceMin (uint8-ok).
CAST_OUTS = {'A_nb8_flat_f', 'P_nb_flat_f'}
GREATERS_TO_REWIRE = {'A_nb8_has8', 'pos_valid'}


def build():
    m = onnx.load(BASE)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    assert 'zero_u8' in inits, 'expected existing uint8 zero const'
    nodes = []
    for n in g.node:
        if n.op_type == 'Cast' and n.output[0] in CAST_OUTS:
            nn = h.make_node('Cast', list(n.input), list(n.output), to=TP.UINT8)
            if n.name:
                nn.name = n.name
            nodes.append(nn)
        elif n.op_type == 'Greater' and n.output[0] in GREATERS_TO_REWIRE:
            ins = [inp if inp != 'zero_f' else 'zero_u8' for inp in n.input]
            nn = h.make_node('Greater', ins, list(n.output))
            if n.name:
                nn.name = n.name
            nodes.append(nn)
        else:
            nodes.append(n)
    # rebuild graph WITHOUT carrying stale value_info for flipped tensors (let inference redo)
    flipped = compute_flip(m)
    ng = h.make_graph(nodes, g.name, list(g.input), list(g.output), list(g.initializer))
    for vi in g.value_info:
        if vi.name not in flipped:
            ng.value_info.append(vi)
    return h.make_model(ng, opset_imports=list(m.opset_import))


def compute_flip(m):
    from onnx import shape_inference
    g = shape_inference.infer_shapes(m).graph
    dt = {vi.name: vi.type.tensor_type.elem_type
          for vi in list(g.value_info) + list(g.output) + list(g.input)}
    TT = {'ReduceSum', 'ReduceMin', 'ReduceMax', 'Reshape', 'Squeeze', 'Unsqueeze',
          'Concat', 'Transpose', 'Slice', 'Gather', 'TopK', 'Pad', 'Identity',
          'Min', 'Max', 'Mul', 'Add', 'Sub', 'Where'}
    flip = set(CAST_OUTS)
    ch = True
    while ch:
        ch = False
        for n in g.node:
            if any(i in flip for i in n.input) and n.op_type in TT:
                outs = [n.output[0]] if n.op_type == 'TopK' else list(n.output)
                for o in outs:
                    if o and o not in flip and dt.get(o) == TP.FLOAT16:
                        flip.add(o); ch = True
    return flip


if __name__ == '__main__':
    m = build()
    onnx.save(m, OUT)
    print('saved', OUT)
