# Setup on a new machine (macOS)

The git repo holds only code and docs. The raw competition data, the Python
environment, generated submissions, and the ONNX model artifacts are **not** in
git (they are large/derived — see `.gitignore` and `AGENTS.md`). Restore them as
follows.

## 1. Clone

```bash
git clone https://github.com/jahankazimi078/2026NeuroGolfChampionship.git
cd 2026NeuroGolfChampionship
```

## 2. Python environment (uv, Python 3.14.5)

The env was built with [uv](https://docs.astral.sh/uv/). Install uv, then let it
provision Python 3.14.5 and the dependencies from `pyproject.toml`:

```bash
brew install uv          # or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.14.5
uv sync                  # creates .venv/ and installs deps (incl. kaggle CLI)
```

Run anything via `uv run …` or activate with `source .venv/bin/activate`.
Note: Python 3.14 is recent — if a wheel (e.g. `onnxruntime`) has no macOS
arm64 build yet, pin to the newest version that does, or fall back to
Python 3.13 by editing `requires-python` in `pyproject.toml`.

## 3. Kaggle credentials + competition data

Get an API token from <https://www.kaggle.com/settings> (Account → "Create New
Token"), then:

```bash
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

# Accept the competition rules once on the website, then:
mkdir -p data/raw/neurogolf-2026
uv run kaggle competitions download -c neurogolf-2026 -p data/raw/neurogolf-2026
cd data/raw/neurogolf-2026 && unzip -q neurogolf-2026.zip && cd -
```

This must reproduce `data/raw/neurogolf-2026/taskNNN.json` (400 tasks) plus the
`neurogolf_utils/` harness. Treat `data/raw/` as immutable.

## 4. Best-solution artifacts (to continue the optimization loop)

The current best run's 268 ONNX models are published as a GitHub Release asset
(they are needed by the combine step, which layers new models on top of the best
run). Restore them:

```bash
gh release download best-53540411 -p best_run_53540411.zip
mkdir -p best_solution/runs && unzip -q best_run_53540411.zip -d best_solution/runs
```

`best_solution/metadata.json` (tracked in git) already points at run `53540411`
(public score **846.83**).

## 5. Verify

```bash
uv run python scripts/build_template_submission.py   # rebuilds + validates task001
```

If that prints a validated task001 model, the toolchain and data are wired up.
From here, follow the loop in `AGENTS.md` / `goal.md` and the history in
`experiments.md`.
