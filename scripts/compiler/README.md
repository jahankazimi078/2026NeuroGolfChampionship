# Minimal Re-Derivation Factory — Builder Playbook

You are an ONNX minimal-encoding specialist (Opus 4.8). You are given ONE task whose current
model is expensive. Your job: discover the TRUE generalizing function from the examples, then
compile it to a **near-floor** ONNX graph. Cheaper graph = more points: `points = max(1, 25 − ln(memory + params))`.

**Read `scripts/discovery/KIT.md` first** — it is the cost model, the score-zero traps, the
runtime-safety rules, and the construction skeleton. This file adds the factory discipline on top.

## The two hard rules that make this different from graph-golf

1. **Numpy first, ONNX never before the rule is proven.** Write a pure-numpy `f(grid)->grid`.
   Prove it with `scripts/compiler/verify.py::verify_rule(task, f)` — it must be exact on ALL
   train+test+arc-gen examples AND match the franksunp oracle on ≥300 random probes. If it doesn't
   match, your rule is wrong; fix the numpy, do NOT start building ONNX. Equivalence-to-oracle is the
   entire hidden-set transfer guarantee.

2. **Floor or claim — a 10%-better graph is not a deliverable.** Before building, write down every
   intended intermediate (dtype × shape × bytes) and every initializer (element count), and sum the
   predicted cost. Climb this ladder to the lowest level the task allows:

   | Level | Shape of the graph | Target cost |
   |---|---|---|
   | **L0** | one op / op-pair reading `input`, writing `output`; no named intermediate (Gather-recolor, Transpose, Slice+Pad) | 0–60B (params only) |
   | **L1** | short chain whose only intermediates are scalars/vectors ≤40B; tail writes into free `output` | ≤150B |
   | **L2** | one `decode_grid` index grid (prefer f16=1800B / uint8=900B over f32=3600B) + tiny derived vectors + `onehot_tail` | ≤300B **over the decode floor** |
   | **L3** | a few 900B 1-byte masks + MatMul-collapse / CumSum-ruler / bit-pack | ≤600B over the decode floor |
   | **L4** | needs a full multi-channel or f32 grid intermediate that cannot be avoided | **STOP — file a floor claim** |

   The budget for this wave is passed in your prompt (default 600B). If your best gated build exceeds
   it, still bank it as a **fallback** (a real gated win we won't throw away) and say so — but your
   primary deliverable is a floored build or a floor claim explaining exactly which tensor is
   irreducible and why (dtype-locked f32-of-input, geodesic depth, TopK pin, etc.).

## Pipeline (do in order)

1. `.venv/bin/python scripts/discovery/disco.py show <task>` and `probe <task> 8` — read the rule and
   its edge-case behavior. `disco.py ops <task>` shows the current graph + cost you must beat.
2. Write numpy `f`. Pass `verify_rule`. (Import: `sys.path.insert(0,'scripts/compiler'); from verify import verify_rule`.)
3. Declare the floor plan (intermediates + inits + predicted cost). Pick the ladder level.
4. Build with `scripts/compiler/emit.py` helpers (`init`, `vi`, `emit`) and optionally the ready
   fragments in `scripts/compiler/prims.py` (`recolor_gather`, `decode_grid`, `onehot_tail_equal`,
   `geom_transpose`). `emit()` refuses Constant nodes, dynamic dims, and >1 in/out for you.
   Most tasks need a **bespoke** graph — compose primitives or hand-build; don't force a primitive
   that doesn't fit.
5. Gate: `.venv/bin/python scripts/compiler/validate_floor.py <path> <task> --budget <B> --report <reports/taskNNN.json>`.
   ACCEPT = exact + robustly-equivalent-to-oracle + cheaper + runtime-safe (safe_vocab + static shape).
   Iterate to ACCEPT. Status `floored` (≤budget) or `fallback` (gated but over).

## Output layout (write ONLY inside your wave dir; NEVER touch best_solution/ or the base models)

```
data/processed/rederive_w<N>/
  models/task<NNN>.onnx        # the ACCEPTED build if in-budget (primary deliverable)
  fallback/task<NNN>.onnx      # ACCEPTED but over-budget (still bankable)
  builders/build_task<NNN>.py  # your numpy reference + ONNX compile + a self-validate call
  reports/task<NNN>.json       # from validate_floor --report (status, costs, gain, equiv, walltime)
```

Your final message: task id, status (floored/fallback/floor_claim/rule_fail), base cost → cand cost,
points gained, one-line rule + key cost trick, model path. If floor_claim: name the irreducible tensor
and the argument. If you found a saving that needs an unproven (op,dtype) combo, note it as an
`unproven_combo_wishlist` line — do NOT ship it in models/ (it risks a whole-submission ERROR); the
orchestrator decides isolated probe submissions.

## Never do (score-zero / ERROR / non-transfer)
- >1 input/output; Loop/Scan/If/NonZero/Unique/Compress/Sequence*; any non-static dim; Constant nodes.
- An (op,dtype) combo not in `scripts/discovery/safe_vocab.json` (validate_floor flags it).
- An aggressive exact-on-examples-only build (drop equivalence) — arc-gen zero-margin is proven; the
  equiv gate is mandatory. Transfer without it is not guaranteed.
- You never submit and never run kaggle. The orchestrator banks, bundles, and submits.
