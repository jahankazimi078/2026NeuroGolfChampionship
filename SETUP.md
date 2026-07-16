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

## 2. Python environment (uv, Python 3.14)

The env was built with [uv](https://docs.astral.sh/uv/). `requires-python` is
pinned to `>=3.14,<3.15` and `.python-version` selects the 3.14 series — this
matters because `onnxruntime` only ships `cp314` wheels (no 3.15 / prerelease
builds), so the env must stay on 3.14. Install uv, then:

```bash
brew install uv          # or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.14
uv sync                  # creates .venv/ and installs deps from uv.lock (incl. kaggle CLI)
```

Run anything via `uv run …` or activate with `source .venv/bin/activate`.
Note: do NOT widen `requires-python` to allow 3.15 — uv will grab the newest
interpreter and `onnxruntime` has no matching wheel, so `uv sync` fails. The
committed `uv.lock` keeps resolution reproducible. If a needed wheel ever lacks
a 3.14 arm64 build, fall back to Python 3.13 by editing `requires-python`.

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

## 4. Best-solution artifacts

The final run contains 400 ONNX models. Generated model packs are intentionally
not tracked by Git. Restore the final release asset with:

```bash
gh release download final-54746975 -p submission.zip
mkdir -p best_solution/runs/54746975
unzip -q submission.zip -d best_solution/runs/54746975/models
cp submission.zip best_solution/runs/54746975/submission.zip
```

`best_solution/metadata.json` is the canonical record for run `54746975`
(public score **7398.77**).

## 5. Verify

```bash
uv run python scripts/build_template_submission.py   # rebuilds + validates task001
uv run python -m unittest discover -s tests
```

If those commands pass, the toolchain and data are wired up. The competition is
closed, so `AGENTS.md` should be read as an archive of the original optimization
workflow rather than an instruction to submit new entries.
