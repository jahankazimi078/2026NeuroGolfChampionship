"""Golf task191 tail: color_30 is a Pad->[1,1,30,30] f16 (1800B) feeding the final
Equal(color_30, col_idx[0..9]). The color values are integers 0..10, so downcast the
output-assembly tail to uint8: Cast color_23 -> uint8, Pad in uint8 (sentinel 10),
and compare against a uint8 col_idx. Saves color_30 1800B -> 900B (minus the small
529B cast). Equal output (bool) is unchanged; grader argmaxes it identically."""
import sys, onnx, numpy as np
from onnx import helper as h, numpy_helper as nh, TensorProto as TP
ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[1])
BASE = ROOT + '/data/processed/golf_safe4/models/task191.onnx'
OUT = ROOT + '/data/processed/golfwave2/task191.onnx'


def build():
    m = onnx.load(BASE)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    nodes = []
    for n in g.node:
        if n.output[0] == 'color_30':
            # original: Pad(color_23, pads, sentinel_color_10_f16) -> color_30 (f16)
            # new: Cast color_23 -> u8 ; Pad(u8, pads, sentinel u8) -> color_30 (u8)
            nodes.append(h.make_node('Cast', ['color_23'], ['color_23_u8'], to=TP.UINT8))
            nodes.append(h.make_node('Pad',
                                     ['color_23_u8', n.input[1], 'sentinel_color_10_u8'],
                                     ['color_30']))
        elif n.output[0] == 'output':
            # original: Equal(color_30, col_idx_10x1x1 f16). Now color_30 is u8 -> compare u8.
            nodes.append(h.make_node('Equal', ['color_30', 'col_idx_10x1x1_u8'], ['output']))
        else:
            nodes.append(n)
    new_inits = list(g.initializer)
    new_inits.append(nh.from_array(np.array(10, dtype=np.uint8), 'sentinel_color_10_u8'))
    new_inits.append(nh.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1),
                                   'col_idx_10x1x1_u8'))
    ng = h.make_graph(nodes, g.name, list(g.input), list(g.output), new_inits)
    for vi in g.value_info:
        if vi.name != 'color_30':  # color_30 dtype changed; let inference recompute
            ng.value_info.append(vi)
    return h.make_model(ng, opset_imports=list(m.opset_import))


if __name__ == '__main__':
    m = build()
    onnx.save(m, OUT)
    print('saved', OUT)
