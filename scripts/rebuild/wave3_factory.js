export const meta = {
  name: 'neurogolf-rebuild-wave3',
  description: 'Minimal-ONNX rebuild factory wave 3: one agent per remaining moderate/trivial task derives the rule, numpy-verifies on ALL examples, emits a tiny opset graph exact-and-smaller than the current model',
  phases: [{ title: 'Rebuild', detail: 'one agent per task: derive rule -> numpy verify -> minimal ONNX -> self-gate exact+smaller' }],
}

const ROOT = '.'  // repo root (run scripts from the repository root)
const BASE = `${ROOT}/best_solution/runs/53588538/models`
const WAVE = `${ROOT}/data/processed/rebuild_w3`

const SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['task', 'status', 'cost_base', 'rule', 'note'],
  properties: {
    task: { type: 'integer' },
    status: { type: 'string', enum: ['built', 'failed'] },
    cost_new: { type: ['number', 'null'] },
    cost_base: { type: 'number' },
    gain: { type: ['number', 'null'] },
    wrong: { type: ['integer', 'null'] },
    rule: { type: 'string' },
    note: { type: 'string' },
  },
}

function mkPrompt(t) {
  const ts = String(t).padStart(3, '0')
  return `You are a NeuroGolf ONNX golf specialist. Rebuild ONE task's model as a MINIMAL opset graph that is EXACT on all examples and SMALLER than the current model. This is code-golf for neural nets: smaller model = more points. Push for the TRUE minimal form (1-3 nodes), not just any smaller graph.

## Task ${t}
First, read ${WAVE}/specs.json and find the entry whose "task" == ${t}: it has "family", "difficulty", "current_cost" (the cost you must beat), "current_pts", a hypothesized "rule", and a minimal-graph "sketch". VERIFY the rule against ALL examples (it may be wrong/incomplete) and improve on the sketch. You must beat current_cost; aim to beat it by a LOT (target a 1-3 node graph ~300-10000 cost => 20-22 pts). Also run score_model("${BASE}/task${ts}.onnx", ${t}) to confirm the exact current cost.

## Files
- Task examples: ${ROOT}/data/raw/neurogolf-2026/task${ts}.json  (keys: train, test, arc-gen; each a list of {input, output} integer grids, colors 0-9, <=30x30).
- Current model to beat: ${BASE}/task${ts}.onnx
- Reference builder to MIMIC exactly (structure, opset 12, ir_version 8, checker, save): ${ROOT}/scripts/rebuild/w1_task239.py  (also w1_task262.py is a tiny example). Many w2_task*.py in ${ROOT}/scripts/rebuild/ are worked examples of varied families.
- Scorer: ${ROOT}/scripts/golf_equiv.py  -> score_model(path, task) returns (wrong, mem, params, points). wrong==0 means exact on ALL train+test+arc-gen.

## Scoring facts (EXPLOIT THESE to minimize cost)
- cost = mem + params. memory counts ONLY intermediate tensors (static shape x dtype itemsize); the graph 'input' and 'output' tensors are FREE. params = total ELEMENT COUNT of all initializers/Constants (dtype-irrelevant).
- The harness thresholds output>0.0, so OUTPUT MAY BE ANY DTYPE (bool/uint8/fp16) — a final Equal/Greater/Cast to bool is FREE (output tensor not counted). Output semantics: exactly one channel >0 per cell inside the expected output grid; all channels <=0 outside it (pad region must be all <=0).
- So a 1-node graph (e.g. Conv/Gather input->output) costs only its params. PUSH FOR 1-3 nodes. Use bool/uint8 intermediates not fp32; avoid large (1,10,30,30) fp32 intermediates; prefer Gather/Slice/Pad/Conv/ReduceSum/Where/Equal over per-pixel arithmetic chains.
- opset <= 21 OK (use 12 like the reference). BANNED ops (scorer skips them -> unmeasurable): Loop, Scan, NonZero, Unique, Compress, Sequence*, If/subgraphs, dynamic shapes. Keep all shapes static.
- DO NOT USE Einsum: it crashes the Kaggle grader (its output shape is left non-static there -> memory calc returns None -> scorer errors the WHOLE submission). Use Conv / MatMul / Gather / ReduceSum / Mul+ReduceSum instead. Keep every intermediate's shape trivially static.
- one-hot of a computed int m over index vector i: relu(1-(i-m)^2). step mask: clip(x,0,1). present mask (real vs padding): ReduceSum(input,axes=[1]); multiply final by present so pad cells stay 0.

## TRANSFER SAFETY (critical — a rebuild that is exact on local examples but wrong on Kaggle's HIDDEN examples scores 0 for the task, a net LOSS vs the current model)
- The hidden examples are drawn from the SAME position-anchored distribution as arc-gen. A genuine RULE that is exact on ALL ~260 arc-gen examples transfers. An OVERFIT rule (hard-coded sizes/colors/positions that merely happen to fit the examples) does NOT.
- So: derive the GENERAL rule and make it handle the full variation present across examples (varying sizes, colors, positions, counts). Never hard-code per-example lookup tables. If arc-gen has few/non-diverse examples, be extra careful the rule is principled, not fitted.

## Procedure (do ALL, in order)
1. Read the task JSON. Load train+test+arc-gen. Write a numpy function implementing the transformation and ASSERT it reproduces output EXACTLY for EVERY example (print count, e.g. 267/267). If the triage rule fails any example, fix the rule until 100% exact. If you cannot find an exact GENERAL rule, status=failed.
2. Build the ONNX graph in ${ROOT}/scripts/rebuild/w3_task${ts}.py (mimic the reference), saving to ${WAVE}/task${ts}.onnx. Run onnx.checker + shape_inference. Make the graph as small as possible (target 1-3 nodes, bool/uint8 intermediates).
3. Self-verify: run score_model("${WAVE}/task${ts}.onnx", ${t}). REQUIRE wrong==0 AND cost(mem+params) < current_cost. If wrong>0, fix the graph. If not smaller, golf harder (fewer/smaller intermediates, smaller dtypes, fold constants). Iterate until minimal.
4. Only if wrong==0 AND smaller: status=built. Otherwise status=failed (leave no broken onnx — delete it if it doesn't pass).

## Rules
- Verify in numpy on ALL examples BEFORE building ONNX. Exactness on arc-gen is what makes the rule transfer.
- Do NOT submit to Kaggle. Do NOT touch any file other than your w3_task${ts}.py and task${ts}.onnx.
- Use ${ROOT}/.venv/bin/python for all python.

Return the structured result: task, status, cost_new (mem+params or null), cost_base (the current cost you measured), gain (points_new - points_current, or null), wrong, rule (the verified rule in one sentence), note (what you did / why failed).`
}

phase('Rebuild')
// args = array of task numbers (ints)
const tasks = (typeof args === 'string' ? JSON.parse(args) : args)
log(`rebuild wave 3: ${tasks.length} tasks`)

const results = await pipeline(
  tasks,
  (t) => agent(mkPrompt(t), { label: `rebuild:t${String(t).padStart(3, '0')}`, phase: 'Rebuild', schema: SCHEMA })
)

const ok = results.filter(Boolean)
const built = ok.filter((r) => r.status === 'built')
const failed = ok.filter((r) => r.status !== 'built')
built.sort((a, b) => (b.gain || 0) - (a.gain || 0))
log(`built ${built.length}/${specs.length}; total self-reported gain ~${built.reduce((a, r) => a + (r.gain || 0), 0).toFixed(1)}`)

return {
  built_tasks: built.map((r) => r.task),
  built: built.map((r) => ({ task: r.task, cost_new: r.cost_new, cost_base: r.cost_base, gain: r.gain, rule: r.rule })),
  failed: failed.map((r) => ({ task: r.task, note: r.note })),
  built_count: built.length,
  total_gain_selfreport: built.reduce((a, r) => a + (r.gain || 0), 0),
}
