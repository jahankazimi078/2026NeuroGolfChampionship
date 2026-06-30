#!/usr/bin/env python
"""task358 minimal ONNX rebuild.

Rule (verified exact on all 265 train+test+arc-gen examples):
  Input is a small "plus"/cross of colored cells: a center cell at (cr,ccol)
  with a horizontal arm (contiguous run of L colored cells in row cr) and a
  vertical arm (contiguous run of L colored cells in col ccol).  L is the same
  for both arms and is always 3 or 4 in this distribution.
  Output: the center row cr is the horizontal arm tiled periodically (period L)
  across the whole row; the center column ccol is the vertical arm tiled
  periodically (period L) down the whole column; everything else is background.

Key golf trick: work on a single (1,1,30,30) color-INDEX grid (value 0..9 per
cell), not the 10-channel one-hot.  Tiling is linear, so it copies the color
value; periodic tiling of a contiguous run of length L by period L = right /
left multiply by T_L[s,d] = 1 iff (d-s)%L==0 (each residue class has exactly one
arm cell -> tiles with no overlap).  All heavy intermediates are (1,1,30,30).
The final one-hot is produced for FREE by Equal(out_color, [0..9]) (the graph
'output' tensor is not counted), AND-ed with the in-grid mask so the padded
region and background channel come out correct.

Graph (opset 12).
"""
import sys, os, json
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w4/task358.onnx'
N = 30


def build_T(L):
    T = np.zeros((N, N), np.float32)
    for s in range(N):
        for d in range(N):
            if (d - s) % L == 0:
                T[s, d] = 1.0
    return T


T3 = build_T(3)
T4 = build_T(4)
IDX = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
CHV = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)  # channel index weights


def build():
    H16 = TensorProto.FLOAT16
    diffT = (T4 - T3)
    inits = [
        helper.make_tensor('cgk', TensorProto.FLOAT, [1, 10, 1, 1], CHV.flatten().tolist()),
        helper.make_tensor('onek', TensorProto.FLOAT, [1, 10, 1, 1], [1.0] * 10),
        helper.make_tensor('idx', H16, [1, 10, 1, 1], IDX.flatten().astype(np.float16).tolist()),
        helper.make_tensor('t1_5', H16, [], [np.float16(1.5)]),
        helper.make_tensor('t3_5', H16, [], [np.float16(3.5)]),
        helper.make_tensor('zero32', TensorProto.FLOAT, [], [0.0]),
        helper.make_tensor('zero', H16, [], [np.float16(0.0)]),
        helper.make_tensor('neg', H16, [], [np.float16(-1.0)]),
        helper.make_tensor('T3', H16, [1, 1, N, N], T3.flatten().astype(np.float16).tolist()),
        helper.make_tensor('T4', H16, [1, 1, N, N], T4.flatten().astype(np.float16).tolist()),
    ]
    nodes = []
    # color-index grid & in-grid mask via Conv (f32 input -> f32), then presence in f16
    nodes.append(helper.make_node('Conv', ['input', 'cgk'], ['cg32']))         # (1,1,30,30) f32
    nodes.append(helper.make_node('Conv', ['input', 'onek'], ['ingrid32']))    # (1,1,30,30) f32
    nodes.append(helper.make_node('Cast', ['cg32'], ['cg'], to=H16))           # (1,1,30,30) f16
    # presence & arm masks (presence from f32 cg, summed in f16)
    nodes.append(helper.make_node('Greater', ['cg32', 'zero32'], ['presb']))
    nodes.append(helper.make_node('Cast', ['presb'], ['pres'], to=H16))        # (1,1,30,30) f16
    nodes.append(helper.make_node('ReduceSum', ['pres'], ['rowsum'], axes=[3], keepdims=1))  # (1,1,30,1)
    nodes.append(helper.make_node('ReduceSum', ['pres'], ['colsum'], axes=[2], keepdims=1))  # (1,1,1,30)
    nodes.append(helper.make_node('Greater', ['rowsum', 't1_5'], ['crb']))
    nodes.append(helper.make_node('Cast', ['crb'], ['crmask'], to=H16))        # (1,1,30,1)
    nodes.append(helper.make_node('Greater', ['colsum', 't1_5'], ['ccb']))
    nodes.append(helper.make_node('Cast', ['ccb'], ['ccmask'], to=H16))        # (1,1,1,30)
    # L = sum(rowsum*crmask) ; sel4 = L>=3.5 -> period 4
    nodes.append(helper.make_node('Mul', ['rowsum', 'crmask'], ['armrow']))
    nodes.append(helper.make_node('ReduceSum', ['armrow'], ['L'], axes=[0, 1, 2, 3], keepdims=1))
    nodes.append(helper.make_node('Greater', ['L', 't3_5'], ['s4b']))          # bool scalar (L>=3.5 -> period4)
    # Tsel = sel4 ? T4 : T3
    nodes.append(helper.make_node('Where', ['s4b', 'T4', 'T3'], ['Tsel']))     # (1,1,30,30)
    # tile
    # T_L is symmetric, so Tsel^T == Tsel; reuse it for both directions.
    nodes.append(helper.make_node('Mul', ['cg', 'crmask'], ['cgrow']))
    nodes.append(helper.make_node('MatMul', ['cgrow', 'Tsel'], ['Hpart']))
    nodes.append(helper.make_node('Mul', ['cg', 'ccmask'], ['cgcol']))
    nodes.append(helper.make_node('MatMul', ['Tsel', 'cgcol'], ['Vpart']))
    nodes.append(helper.make_node('Max', ['Hpart', 'Vpart'], ['outc']))        # (1,1,30,30)
    # pad cells -> -1 (no channel matches) via Where on in-grid mask (from f32 ingrid)
    nodes.append(helper.make_node('Greater', ['ingrid32', 'zero32'], ['inb'])) # (1,1,30,30) bool
    nodes.append(helper.make_node('Where', ['inb', 'outc', 'neg'], ['outc2'])) # (1,1,30,30)
    # one-hot FREE: output = Equal(outc2, [0..9]) -> (1,10,30,30) bool
    nodes.append(helper.make_node('Equal', ['outc2', 'idx'], ['output']))

    graph = helper.make_graph(
        nodes, 'task358',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info('output', TensorProto.BOOL, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return model


def verify_numpy():
    task = json.load(open(f'{ROOT}/data/raw/neurogolf-2026/task358.json'))

    def onehot(g):
        H, W = g.shape
        x = np.zeros((1, 10, 30, 30), np.float32)
        for r in range(H):
            for c in range(W):
                x[0, g[r, c], r, c] = 1.0
        return x

    def sim(x):
        cg = (x * CHV).sum(1, keepdims=True)            # (1,1,30,30) color value
        ingrid = x.sum(1, keepdims=True)
        pres = (cg > 0).astype(np.float32)
        rowsum = pres.sum(3, keepdims=True)
        colsum = pres.sum(2, keepdims=True)
        crmask = (rowsum > 1.5).astype(np.float32)
        ccmask = (colsum > 1.5).astype(np.float32)
        L = (rowsum * crmask).sum()
        Tsel = T3 * float(L < 3.5) + T4 * float(L >= 3.5)  # symmetric
        cgrow = cg * crmask
        cgcol = cg * ccmask
        Hpart = np.einsum('bxrs,sd->bxrd', cgrow, Tsel)
        Vpart = np.einsum('hd,bxhw->bxdw', Tsel, cgcol)
        outc = np.maximum(Hpart, Vpart)                 # (1,1,30,30)
        outc2 = np.where(ingrid > 0, outc, -1.0)
        idx = IDX                                       # (1,10,1,1)
        return outc2 == idx                             # (1,10,30,30)

    bad = 0
    tot = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task[split]:
            tot += 1
            g = np.array(ex['input'])
            og = np.array(ex['output'])
            exp = np.zeros((1, 10, 30, 30), bool)
            for r in range(og.shape[0]):
                for c in range(og.shape[1]):
                    exp[0, og[r, c], r, c] = True
            if not np.array_equal(sim(onehot(g)), exp):
                bad += 1
    print(f'numpy sim: {bad} wrong of {tot}')
    return bad == 0


def main():
    assert verify_numpy(), 'numpy simulation failed'
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, 358)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={(mem + params) if mem is not None else None} '
          f'points={points if points is not None else None}')


if __name__ == '__main__':
    main()
