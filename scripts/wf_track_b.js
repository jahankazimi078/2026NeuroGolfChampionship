export const meta = {
  name: 'neurogolf-track-b-minimal-models',
  description: 'Hand-derive minimal opset-10 ONNX for the heaviest NeuroGolf tasks to beat public-pack model size',
  phases: [
    { title: 'Analyze', detail: 'triage each heavy task: derive rule, judge if a much-smaller ONNX is feasible' },
    { title: 'Build', detail: 'implement + exactly verify minimal models for feasible tasks' },
  ],
}

let TARGETS = [255,101,158,133,96,286,367,233,285,209,18,366,66,77,2,29]
if (Array.isArray(args)) TARGETS = args
else if (typeof args === 'string') { try { const p = JSON.parse(args); if (Array.isArray(p)) TARGETS = p } catch (e) {} }

const CONTEXT = `
PROJECT: Kaggle neurogolf-2026 (code-golf for ONNX over ARC grid puzzles). Repo root is the CWD.
GOAL: For ONE task, build a MINIMAL opset-10 ONNX model that maps one-hot input (1,10,30,30) to
the output grid (same shape, argmaxed+cropped), EXACT on ALL examples, and MUCH SMALLER (lower
mem+params) than the current model. All tasks are already solved; the only win is SMALLER size.

SCORING: score = max(1, 25 - ln(memory_bytes + params)). memory counts EVERY intermediate tensor
(elements x dtype-size; input/output excluded). These heavy tasks are MEMORY-DOMINATED, so the win
comes from FEWER and SMALLER intermediates (fewer ops, smaller dtypes like int8/float16/bool where
exactness is preserved, grouped Conv group=G to shrink weights, avoid full 30x30x10 float tensors
where a smaller shape suffices).

HARD RULES:
- Opset 10. float Equal unavailable (Cast to int64 then Equal). Clip uses min/max attributes.
  Mod(int64) and Where exist. Exact one-hot of computed int m over index vec i: relu(1-(i-m)^2).
  Exact step mask: clip(x,0,1). Integer-valued float32 math must stay < 2^24.
- Padding: cells outside the active grid are all-zero across channels; present = ReduceSum(input,axes=[1]);
  multiply final output by present so it is zero outside the active grid.
- The model MUST GENERALIZE (implement the actual transformation rule), NOT memorize/lookup the
  examples. A lookup that is locally exact but does not generalize scores ~1 on Kaggle's HIDDEN
  examples = a big regression. Derive the rule and prove it on ALL examples incl. the full arc-gen set.

DATA: task JSON at data/raw/neurogolf-2026/task{NNN:03d}.json with keys train/test/arc-gen, each a
list of {input, output} integer grids. NOTE: neurogolf_utils.load_examples hardcodes /kaggle/input,
so load the JSON DIRECTLY with json.load, do not call load_examples.

CURRENT MODEL to beat (size): best_solution/runs/53580105/models/task{NNN:03d}.onnx
REFERENCE BUILDERS to model your code after: ls scripts/build_*.py (e.g. scripts/build_wf_c2_boxcross.py).

VALIDATION (mandatory, mirror neurogolf_utils.verify_network) — use exactly this pattern:
  import sys; sys.path.insert(0,'data/raw/neurogolf-2026/neurogolf_utils'); import neurogolf_utils as U
  import onnx, onnxruntime as ort, json, math, os, tempfile
  ex = json.load(open(f'data/raw/neurogolf-2026/task{NNN:03d}.json'))
  san = U.sanitize_model(onnx.load(PATH))           # must not be None
  o = ort.SessionOptions(); o.enable_profiling=True
  o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
  with tempfile.TemporaryDirectory() as td:
    o.profile_file_prefix=os.path.join(td,'p'); s=ort.InferenceSession(san.SerializeToString(),o)
    _,w1,_=U.verify_subset(s, ex['train']+ex['test']); _,w2,_=U.verify_subset(s, ex['arc-gen'])
    tr=s.end_profiling(); mem,params=U.score_network(san,tr)
  assert w1+w2==0           # EXACT on every example
  cost = mem+params; pts = max(1.0, 25.0-math.log(max(1.0,cost)))
Use the project venv: .venv/bin/python.
`

phase('Analyze')
const analyses = await parallel(TARGETS.map(t => () =>
  agent(
    `${CONTEXT}\n\nTASK ${t}: Read data/raw/neurogolf-2026/task${String(t).padStart(3,'0')}.json and inspect ALL examples. ` +
    `Derive the exact transformation rule (be specific and general — it must hold on every example). ` +
    `Inspect the current model best_solution/runs/53580105/models/task${String(t).padStart(3,'0')}.onnx to see why it is large. ` +
    `Judge whether a minimal opset-10 ONNX with far smaller intermediate memory is FEASIBLE. ` +
    `Do NOT build it yet — just analyze. Return the rule, feasibility, and a concrete construction sketch.`,
    { label: `analyze:t${t}`, phase: 'Analyze', schema: {
      type: 'object', additionalProperties: false,
      required: ['task','rule','feasible','approach','est_cost_reduction'],
      properties: {
        task: { type: 'integer' },
        rule: { type: 'string', description: 'the exact, general transformation rule' },
        feasible: { type: 'string', enum: ['high','medium','low'], description: 'confidence a much-smaller exact ONNX is buildable' },
        approach: { type: 'string', description: 'concrete opset-10 construction sketch (ops, shapes, dtypes)' },
        est_cost_reduction: { type: 'string', description: 'rough expected mem+params vs current, or why not reducible' },
      } } }
  ).then(r => ({...r, task: t}))
))

const feasible = analyses.filter(Boolean).filter(a => a.feasible === 'high' || a.feasible === 'medium')
log(`Analyze done: ${analyses.filter(Boolean).length} analyzed, ${feasible.length} feasible (high/medium)`)

phase('Build')
const builds = await parallel(feasible.map(a => () =>
  agent(
    `${CONTEXT}\n\nTASK ${a.task}: Build the minimal model now.\n` +
    `Derived rule: ${a.rule}\nApproach: ${a.approach}\n\n` +
    `Write a self-contained builder scripts/wf_b_task${String(a.task).padStart(3,'0')}.py that constructs the ONNX graph and ` +
    `writes it to data/processed/wf_b/task${String(a.task).padStart(3,'0')}.onnx. Run it with .venv/bin/python. ` +
    `Then VALIDATE with the mandatory pattern above: it MUST be exact (w1+w2==0) on train+test+arc-gen AND have ` +
    `cost (mem+params) STRICTLY LESS than the current model's cost. Compare against the current model's cost (compute it the same way). ` +
    `Only report success=true if BOTH hold and you are confident the rule GENERALIZES (not a lookup). ` +
    `Iterate until it works or you conclude it is infeasible.`,
    { label: `build:t${a.task}`, phase: 'Build', schema: {
      type: 'object', additionalProperties: false,
      required: ['task','success','model_path','new_cost','current_cost','new_points','generalizes','notes'],
      properties: {
        task: { type: 'integer' },
        success: { type: 'boolean', description: 'true ONLY if exact on all examples AND smaller than current' },
        model_path: { type: 'string' },
        new_cost: { type: 'number' },
        current_cost: { type: 'number' },
        new_points: { type: 'number' },
        generalizes: { type: 'string', description: 'why this is a general rule, not a memorizer' },
        notes: { type: 'string' },
      } } }
  ).then(r => ({...r, task: a.task}))
))

const wins = builds.filter(Boolean).filter(b => b.success && b.new_cost < b.current_cost)
log(`Build done: ${wins.length} verified smaller-and-exact models`)
return {
  analyzed: analyses.filter(Boolean).length,
  feasible: feasible.map(a => a.task),
  wins: wins.map(w => ({task: w.task, path: w.model_path, new_cost: w.new_cost, current_cost: w.current_cost,
                        gain_pts: Math.round((w.new_points - (25-Math.log(w.current_cost)))*1000)/1000, generalizes: w.generalizes})),
}
