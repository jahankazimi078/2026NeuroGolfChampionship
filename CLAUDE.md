# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A solution for the Kaggle competition `neurogolf-2026` — "code golf" for neural networks over ARC-style grid puzzles. There are 400 tasks (`data/raw/neurogolf-2026/taskNNN.json`, each with `train`, `test`, and `arc-gen` example lists of integer grids, colors 0–9, max 30x30). For each task you may submit one ONNX model that maps a one-hot input grid `(1, 10, 30, 30)` to an output grid of the same shape (input is zero-padded to 30x30; output is argmaxed and cropped to the expected size). A task scores points only if the model is exact on **all** examples (train + test + arc-gen): `points = max(1.0, 25.0 - ln(memory_bytes + params))` — so smaller models score more. A submission is a zip of `taskNNN.onnx` files; total score is the sum over solved tasks.

`AGENTS.md` and `goal.md` define the operating loop (read them); `experiments.md` is the append-only experiment log and the source of truth for what has been tried, the current best public score, and the current best submission ref.

## Commands

Python lives in the project venv (Python 3.14, deps: numpy, onnx, onnxruntime, matplotlib):

```fish
.venv/bin/python scripts/<builder>.py [--task-ids 2 4 5 ...]   # build + locally validate template models
```

Each `scripts/build_*.py` is self-contained: it scans candidate tasks, builds ONNX models for those matching its rule family, verifies them exactly against all examples, and writes `taskNNN.onnx` files plus a metrics JSON to a timestamped dir under `data/processed/`. There is no test suite or linter — the builder run *is* the local validation; never submit a model that didn't validate locally.

Combine validated models (typically new models layered on top of the current best run) into a submission:

```fish
.venv/bin/python scripts/combine_submission_artifacts.py \
  --model-dir best_solution/runs/<best_ref>/models \
  --model-dir data/processed/<new_run>/models \
  --metrics <metrics.json> ... --label <description>
```

This produces `submissions/submission_<timestamp>.csv` and `.zip`. Kaggle requires the uploaded file to be named exactly `submission.zip`, so copy before submitting:

```fish
cp submissions/submission_<timestamp>.zip submissions/submission.zip
kaggle competitions submit -c neurogolf-2026 -f submissions/submission.zip -m "message"
kaggle competitions submissions -c neurogolf-2026   # fetch the public score (100 submissions/day budget)
```

## Architecture

- **Per-task templates, not one model.** The approach is a library of rule families, one builder script per family (Kronecker tiling, color-map Gather, geometric flips/crops, dense/compact exact-lookup memorizers, patch lookup, L-path connectors, count-based upscaling, flood fill, etc.). Each builder detects whether a task's examples match its rule, then emits a hand-constructed minimal ONNX graph. Adding coverage means writing a new builder for an unsolved task family or shrinking an existing model's memory+params.
- **`data/raw/neurogolf-2026/neurogolf_utils/neurogolf_utils.py`** is the competition-provided harness — `load_examples`, `verify_network`, `score_network`, memory/param accounting, and the canonical one-hot conversion constants (`_CHANNELS, _HEIGHT, _WIDTH = 10, 30, 30`). Builder scripts add it to `sys.path` and use it for validation; always validate through it rather than reimplementing scoring.
- **`best_solution/`** holds the best-performing submission so far: `metadata.json` points at the current best run (public score, submission ref, model list), and every promoted submission is preserved under `best_solution/runs/<kaggle_submission_ref>/`. Never delete or overwrite prior runs; promote only on public-score improvement.
- **Estimated vs. public score:** each model's `estimated_points` from local validation has so far matched the public-score delta almost exactly, so local estimates are reliable for deciding whether a submission is worth one of the daily slots.

## Conventions (from AGENTS.md)

- One meaningful change per iteration; validate locally before every submission; log every experiment (including non-submitted negative results, so failed ideas aren't repeated) in `experiments.md` with the validation command, artifact paths, submission ref, and public score.
- `data/raw/` is immutable; derived artifacts go in `data/processed/`; every submission CSV+zip stays in `submissions/`.
- Never write Kaggle credentials, raw competition data, or generated artifacts into source-controlled files.
