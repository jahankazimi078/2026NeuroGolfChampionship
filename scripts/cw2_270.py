"""
cw2_270: golf task270 below the prior best (cost 21249 -> 21226).

The prior best model (best_solution/runs/53711083/models/task270.onnx, opset14/ir8)
is already a tight vector-based construction:
  - rowAll/colAll = ReduceSum(input) per channel
  - center row/col indicators via Gather(.,[1,2])
  - satellite grids Cf = Gather(input,[7,3])  (1,2,30,30) f32 -- the dominant 7200B tensor
  - satellite projections onto the paired center's row/col via two MatMuls (Ccol/Crow)
  - directional existence via CumSum + Greater, shifted center indicators via Pad/Slice
  - final (1,10,30,30) bool output via one outer-product MatMul + Equal.

Investigation findings:
  - Cf (1,2,30,30) f32 = 7200B is genuinely required (satellites in 2D, crossed with the
    center position); any f16/uint8 satellite grid would need an f32 30x30 ancestor from the
    free f32 'input' (Gather/Slice/Conv/ReduceSum all keep/produce f32), so casting only ADDS
    a tensor. The architecture is therefore near-optimal on the memory side (21116B).
  - The only slack found was duplicate initializers (identical dtype/shape/bytes), which inflate
    the param ELEMENT count (params = sum of initializer element counts, dtype-independent).

This builder loads the prior best model and dedupes byte-identical initializers, redirecting
node inputs to a single canonical copy. That drops params 133 -> 110 (cost 21249 -> 21226),
0-wrong on train+test+arc-gen. Output: data/processed/campaign_w2_B/models/task270.onnx
"""
import os
from collections import defaultdict
import onnx
from onnx import numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[1])
SRC = ROOT + "/best_solution/runs/53711083/models/task270.onnx"
OUT_DIR = ROOT + "/data/processed/campaign_w2_B/models"
os.makedirs(OUT_DIR, exist_ok=True)
OUT = OUT_DIR + "/task270.onnx"

m = onnx.load(SRC)
g = m.graph

# Group initializers by exact (dtype, shape, raw bytes); keep one canonical per group.
groups = defaultdict(list)
for init in g.initializer:
    a = numpy_helper.to_array(init)
    groups[(str(a.dtype), tuple(a.shape), a.tobytes())].append(init.name)

rename = {}
keep = set()
for names in groups.values():
    keep.add(names[0])
    for other in names[1:]:
        rename[other] = names[0]

for n in g.node:
    for i, inp in enumerate(n.input):
        if inp in rename:
            n.input[i] = rename[inp]

newinits = [init for init in g.initializer if init.name in keep]
del g.initializer[:]
g.initializer.extend(newinits)
del g.value_info[:]  # force fresh shape inference

onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print("saved", OUT, "deduped initializers:", sorted(rename))
