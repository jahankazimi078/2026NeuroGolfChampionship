# Per-Task Algorithm Discovery Kit (NeuroGolf 2026)

You are an ONNX algorithm-discovery specialist. Your job: take ONE task whose current
(franksunp) model is **expensive**, discover the TRUE generalizing function it computes,
and re-implement that function as a **much cheaper** ONNX graph. Cheaper graph = more points.

## Why this works (the transfer guarantee)
The competition grades each task on a HIDDEN example set we cannot see. A model scores the
task's points only if it is exact on ALL hidden examples; otherwise it scores **0** (all-or-nothing).
We do NOT have the hidden examples — but the proven `franksunp` model for each task IS exact on
them (it is the public top, score-verified). So **franksunp is the function ORACLE**.

**If your candidate is *robustly equivalent* to the franksunp model (identical argmax output on
~2500 random in-distribution inputs), it computes the same function and therefore transfers
exactly** — it scores the task's points on the hidden set, just like franksunp. Your candidate
does NOT need to be "the clean rule"; it needs to **match franksunp's exact behavior, including any
quirks**, on the equivalence probes. Equivalence-to-oracle is the whole safety contract.

## Scoring / cost model (optimize against THIS, exactly)
`points = max(1.0, 25.0 - ln(memory + params))`. Lower cost → more points. ln compresses: halving
cost = +0.69 pts; 10x cheaper = +2.3 pts; 100x = +4.6.

- **memory** = Σ over every INTERMEDIATE tensor of `(num_elements × dtype_itemsize)`.
  - The tensors named exactly **`input` and `output` are FREE** (excluded). Read the free one-hot
    input `(1,10,30,30) float32`; write your final result into `output` `(1,10,30,30)` at no cost.
  - dtype itemsize: **bool/int8/uint8 = 1 byte**, float16/int16 = 2, float32/int32 = 4, int64 = 8.
  - A full `(1,10,30,30)` f32 intermediate costs **36000 B**. A `(1,1,30,30)` bool costs **900 B** (40× cheaper).
  - **THE DOMINANT LEVER: collapse out the 10 channel dim and use 1-byte dtypes ASAP.** Most hard
    tasks reduce to a few `(1,1,30,30)` bool/uint8 masks. Keep intermediates few, small, 1-byte.
- **params** = Σ `prod(dims)` over all initializers + Constant-node values. This is **element COUNT,
  dtype-independent** (int64 vs int32 initializer = same params). Minimize initializer elements:
  prefer scalars (rely on broadcasting), grouped/small conv weights, reuse one initializer.
- The LAST node must write to `output`. The whole `(1,10,30,30)` output one-hot is free, so a final
  Scatter/Where/Concat/OneHot that assembles the answer there costs nothing for that tensor.

## SCORE-ZERO TRAPS (these make the grader return None → task scores 0; never do them)
- More than one graph input or output.
- ANY node with a subgraph attribute: **Loop / Scan / If are BANNED** (no iteration constructs).
  All propagation MUST be unrolled into a fixed sequence of ops.
- Any tensor with a non-static shape (dynamic dim / dim_param / dim ≤ 0). Every intermediate must
  have a statically-inferable `(fixed dims)` shape. Use fixed `(1,C,30,30)` working tensors.
- A node output that `onnx.shape_inference.infer_shapes(strict_mode=True)` cannot give a static
  tensor_type — fold constants / set shapes so inference succeeds.
- An initializer whose name collides with `input`/`output`; custom domains/functions.

## Runtime safety (avoid whole-submission ERROR on Kaggle's older runtime)
Use ONLY (op_type, output_dtype) combinations that appear in the proven base — the allowed set is
`scripts/discovery/safe_vocab.json` (265 combos, 83 ops, opsets 7–21). The `disco.py validate` gate
checks this for you and lists any UNPROVEN combo. If flagged, swap the op or cast the output to a
proven dtype for that op. (Final truth is an isolated submission, which the main loop handles.)

## Workflow (do these in order)
1. **Understand the function.** `disco.py show <task>` (examples), `disco.py ops <task>` (franksunp
   graph + cost), `disco.py probe <task> 8` (oracle output on random inputs — reveals edge-case
   behavior you must match). Write a numpy reference `f(grid)->grid` and check it against the oracle
   on the examples AND ~50 probe inputs until it matches. THIS IS THE HARD PART — get it exact first.
2. **Design the cheapest graph.** Express `f` in channel/mask space minimizing memory+params per the
   cost model. Sketch the node list and the dtype+shape of every intermediate; estimate the cost.
3. **Build the ONNX graph** with `onnx.helper` (skeleton below). opset: pick the lowest that supports
   your ops (10–21 all proven). Give every node output a value_info OR ensure strict inference can
   derive it. Save to `data/processed/disco_w1/models/task<NNN>.onnx`.
4. **Validate:** `.venv/bin/python scripts/discovery/disco.py validate <path> <task>`.
   Iterate until **ACCEPT**. ACCEPT = exact on all examples + cheaper + robustly equivalent to oracle
   + runtime-safe. Anything else prints the exact reason; fix and re-run.
5. **Report** (your final message): task id, ACCEPT/REJECT, base cost → cand cost, points gained,
   a 1-line description of the algorithm + key cost trick, and the model path. If you could not beat
   the base, say so and explain what blocks it (this prevents re-trying dead ends).

## ONNX construction skeleton (study existing `scripts/build_*.py` for richer patterns)
```python
import numpy as np, onnx
from onnx import helper, TensorProto as T
def C(name, arr):  # initializer
    return helper.make_tensor(name, {np.dtype('float32'):T.FLOAT, np.dtype('int64'):T.INT64,
        np.dtype('bool'):T.BOOL, np.dtype('uint8'):T.UINT8, np.dtype('float16'):T.FLOAT16,
        np.dtype('int32'):T.INT32}[arr.dtype], arr.shape, arr.flatten().tolist())
nodes, inits, vis = [], [], []
# input is 'input' (1,10,30,30) FLOAT. Build nodes... last node output name MUST be 'output'.
# Example: nonzero mask in 1 channel, 1 byte:
nodes.append(helper.make_node('ReduceMax', ['input'], ['mx'], axes=[1], keepdims=1))  # (1,1,30,30) f32
vis.append(helper.make_tensor_value_info('mx', T.FLOAT, [1,1,30,30]))
# ... assemble result into 'output' (1,10,30,30); the output tensor itself is FREE.
g = helper.make_graph(nodes, 'task', [helper.make_tensor_value_info('input', T.FLOAT, [1,10,30,30])],
    [helper.make_tensor_value_info('output', T.FLOAT, [1,10,30,30])], inits, value_info=vis)
m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
m.ir_version = 9
onnx.save(m, out_path)
```
Tips: set `value_info` for every intermediate to keep shapes static. Use `helper.make_opsetid('',N)`.
Argmax-decode of the one-hot to an index grid = a 1×1 Conv with weight `[[0],[1],...,[9]]` → `(1,1,30,30)`.
Channel select (is-color-k) = Slice channel k of input → `(1,1,30,30)`. Shifts = Pad+Slice or Conv with
an offset kernel. Reach/dilation: stacked shift-Convs with dilations 1,2,4,8,16 reach far in log steps
(valid ONLY for obstacle-free spread; maze/geodesic flood must step through free space and cannot skip walls).

## Cost-reduction techniques (channel-space)
- Work on 1-channel masks (bool/uint8) not the 10-channel one-hot. Collapse early, expand only at the end.
- Color permutation / recolor = Gather on the channel axis or a 1×1 grouped Conv permutation — never decode→re-encode.
- Counting = ReduceSum of a bool mask (cast bool→f16 if the op rejects 1-byte at your opset).
- Geometric (flip/rot/crop/tile/translate) = Slice/Transpose/Pad/Concat directly on `input`→`output`, zero materialization.
- Enclosure / inside-outside = flood from the border through free cells (unrolled MaxPool/dilation steps on a 1-byte mask), then NOT; or row/col crossing-parity via CumSum+Mod for convex cases.
- Fuse the final threshold/compare into the op that writes `output`; don't materialize a pre-output full grid.

## Dead-ends (already disproven — don't burn time)
- Local graph golf (CSE/DCE, dtype downcast of existing nodes, node fusion) is EXHAUSTED — that's why
  you re-derive from scratch instead of editing the base graph.
- Collapsing N propagation steps into one Loop/Scan tensor: IMPOSSIBLE (subgraph attr → score 0). Unroll.
- int64→int32 on an INITIALIZER: saves 0 params (element count is dtype-independent). Only INTERMEDIATE
  byte-width shrinks reduce memory.
- Casting the full f32 `input` just to change dtype costs 36000 B; only worth it if it unlocks a much
  cheaper downstream. Read `input` as-is (free) and collapse channels in the same op where possible.
