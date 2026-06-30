# NeuroGolf 2026

A solution toolkit for the [Kaggle **neurogolf-2026**](https://www.kaggle.com/competitions/neurogolf-2026)
competition — *"code golf" for neural networks* over ARC-style grid puzzles.

## The problem

There are 400 tasks. Each task is a set of input→output grid examples (colors 0–9,
up to 30×30), in the spirit of the [ARC](https://arcprize.org/) abstraction-and-reasoning
puzzles. For each task you submit **one ONNX model** that maps a one-hot input grid
`(1, 10, 30, 30)` to an output grid of the same shape (argmaxed and cropped to the
expected size).

A task scores points only if its model is **exact on every example** (train + test +
arc-gen), and the score rewards *small* models:

```
points = max(1.0, 25.0 - ln(memory_bytes + params))
```

So the game is: solve each task with the **smallest possible exact ONNX graph**. Total
score is the sum over solved tasks.

## The approach

Rather than one big learned model, this repo builds a **library of per-task rule families** —
one self-contained builder script per family. Each builder:

1. Scans candidate tasks and detects which ones match its rule.
2. Verifies the rule in NumPy against **all** examples before any ONNX work.
3. Emits a hand-constructed, minimal ONNX graph (low opset, no learned weights where a
   closed-form construction works).
4. Validates the graph exactly through the competition harness and records its
   memory/param cost.

Families include Kronecker tiling, color-map gather, geometric flips/crops, flood fill,
ray/trail dilation, L-path connectors, count-based upscaling, symmetry repair, lattice
stamping, and many more — see [`scripts/`](scripts/). The `scripts/rebuild/` tree holds
per-task minimal re-derivations, and the ONNX-folding utilities (`fold_*`, `dedupe_*`,
`prune_*`) shrink graphs further.

The emphasis throughout is **exactness + minimality**: a model only counts if it's correct
on every example, and every byte of memory and every parameter costs score.

## Repository layout

| Path | What it is |
|------|------------|
| `scripts/build_*.py` | Rule-family builders (detect → verify → emit minimal ONNX) |
| `scripts/rebuild/` | Per-task minimal re-derivations + harvest/staging tooling |
| `scripts/fold_*`, `dedupe_*`, `prune_*` | ONNX graph-size optimizers |
| `scripts/combine_submission_artifacts.py` | Assemble per-task models into a submission |
| `best_solution/metadata.json` | Small pointer record for the best run |
| `CLAUDE.md` / `AGENTS.md` | Project overview and the operating loop |
| `SETUP.md` | How to set up the environment, data, and tooling on a new machine |

## Not included

By design, the repo holds **only code and docs**. The raw competition data, the Python
environment, generated submissions, and the (large) ONNX model artifacts are not
source-controlled — see [`.gitignore`](.gitignore) and [`SETUP.md`](SETUP.md) for how to
restore them locally.

## Getting started

See [`SETUP.md`](SETUP.md). In short: install [uv](https://docs.astral.sh/uv/), `uv sync`,
download the competition data with the Kaggle CLI, then run a builder, e.g.:

```bash
uv run python scripts/build_template_submission.py   # rebuilds + validates task001
```
