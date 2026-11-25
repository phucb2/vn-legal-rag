---
name: kaggle-experiment
description: >-
  Run Vietnamese Legal RAG indexing and evaluation experiments on free Kaggle GPUs
  (2× T4 by default). Push a private dataset (Dataset.zip + res.csv +
  eval_subset_100.csv + optional faiss_db/), ship code as vn-legal-rag-code,
  run run_experiment.py, watch, and fetch results/*.csv. Use when asked to run
  large-scale RAG evaluations (e.g. full 2,745-pair res.csv) or index builds on
  Kaggle.
---

> **What:** Runbook + driver to run `run_experiment.py` (`--build-index`, dense/bm25/hybrid retrieval, reranking, LLM evaluation) on a Kaggle T4 GPU.
> **When:** Any experiment that fits a T4 within 12 h (e.g. full `2,745`-pair `data/res.csv` evaluation or rebuilding `faiss_db/`).

# Vietnamese Legal RAG on Kaggle

Everything runs from the repo root via one driver:

```bash
D=.agents/skills/kaggle-experiment/scripts/kaggle_rag.py
.venv/bin/python $D --help
```

Use `.venv/bin/python` (and `kaggle` CLI ≥ 2.2: `uv add --dev 'kaggle>=2.2'`).
Authenticate once (`kaggle config view` shows the username; the driver uses it
as owner). Check `.venv/bin/python $D quota` before a long run.

```text
Progress:
- [ ] 1. Private data dataset (once, or when Dataset.zip / res.csv / eval_subset_100.csv / faiss_db change)
- [ ] 2. Push the experiment kernel
- [ ] 3. Watch + fetch results/*.csv
```

## How data and code reach the kernel

| Piece | How it gets there | Size |
| --- | --- | --- |
| Legal corpus | Private dataset `<owner>/vn-legal-rag-data`: `Dataset.zip` (auto-extracted to `export_1/`) | ~97.5 MB |
| Evaluation CSVs | Same dataset: `res.csv` (2,745 pairs) and `eval_subset_100.csv` (100 pairs) | ~6.9 MB |
| Prebuilt FAISS index (optional) | Same dataset with `--include-faiss`: `faiss_db/` (`index.faiss`, `index.pkl`) | ~517 MB |
| Code | Private dataset `<owner>/vn-legal-rag-code`: unpacked `source/` tree (`src/`, `run_experiment.py`, `pyproject.toml`, `scripts/` if present), versioned on every `run` | < 1 MB |
| pip deps | Kaggle image + pip of `pyproject.toml` RAG packages (uses Kaggle's preinstalled CUDA `torch`) | — |

Kaggle caps script kernel source at **1 MB**, so code is not embedded in
`kernel.py`. `data_manifest.json` / `code_manifest.json` are the markers the
kernel searches for under `/kaggle/input`. Re-run `data` whenever `Dataset.zip`,
`res.csv`, `eval_subset_100.csv`, or (if included) `faiss_db/` change.

## 1. Data dataset

```bash
.venv/bin/python $D data
# Or include local faiss_db/ to skip rebuilding the 176,504-chunk index on Kaggle:
.venv/bin/python $D data --include-faiss
```

Creates `<owner>/vn-legal-rag-data` on the first run and adds a new version after
that, then waits for `ready`. Staging lives in `output/kaggle-staging/data/`.

## 2. Run (`run_experiment.py`)

Everything after `--` goes directly to `run_experiment.py`:

```bash
# Example A: Evaluate Hybrid RRF + Qwen2.5-1.5B-Instruct on full 2,745-pair res.csv
.venv/bin/python $D run --name exp009-full-qwen25-1.5b -- \
  --retriever hybrid --llm Qwen/Qwen2.5-1.5B-Instruct --prompt instruct \
  --repetition-penalty 1.15 --eval-csv data/res.csv --sample -1 \
  --output exp009_hybrid_Qwen2.5-1.5B-Instruct_full.csv

# Example B: Build legal-chunked FAISS index and run eval in one kernel
.venv/bin/python $D run --name exp010-legal-chunk --save-index -- \
  --build-index --chunk-strategy legal --index-dir faiss_db_legal \
  --retriever hybrid --llm Qwen/Qwen2.5-1.5B-Instruct --prompt instruct \
  --repetition-penalty 1.15 --eval-csv data/eval_subset_100.csv --sample -1 \
  --output exp010_legal_hybrid_Qwen2.5-1.5B-Instruct_n100.csv
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--name` | required | Run name; kernel id `<owner>/vn-legal-rag-<name>` |
| `--gpus` | `all` | `all` = both T4s; or `0` / `0,1` for `CUDA_VISIBLE_DEVICES` |
| `--max-hours` | `11.5` | Soft stop so output is saved before Kaggle's 12 h hard cap |
| `--save-index` | off | Copy built FAISS index dir into `/kaggle/working/faiss_db/` on exit |
| `--dry-run` | — | Only writes `output/kaggle-staging/kernels/<slug>/` |
| `--reuse-code` | — | Reuse already-pushed `vn-legal-rag-code` (requires clean git tree) |
| `--no-internet` | — | Offline kernel (needs every pip dep and HF model preinstalled) |

Re-using a `--name` pushes a new version and **replaces the previous version's
output**, so fetch before re-using a name.

On the kernel the job: unpacks code to `/tmp/rag_assignment`; links `data/` (and
`faiss_db/` if attached); symlinks `results/` → `/kaggle/working/results`;
installs packages; exposes GPUs per `--gpus`; runs `run_experiment.py`; writes
`train.exit` (or `kjob_failed.txt`). The script **always exits 0** so Kaggle keeps
`/kaggle/working`. Kernel `COMPLETE` does not mean the run succeeded — check
`train.exit`.

## 3. Watch and fetch

```bash
.venv/bin/python $D watch vn-legal-rag-exp009-full-qwen25-1.5b
.venv/bin/python $D fetch vn-legal-rag-exp009-full-qwen25-1.5b
.venv/bin/python $D status vn-legal-rag-exp009-full-qwen25-1.5b
```

`watch` polls `kaggle kernels status`. When the kernel ends, it prints key log
lines, copies any `results/*.csv` into local `results/`, and saves logs
(`stage.log`, `train.exit`, `cmd.txt`, `SOURCE_VERSION`, `kjob_failed.txt`) into
`output/kaggle/<run_name>/`. Exit code 0 means `train.exit` is 0.

**No live logs from the CLI** while a script kernel is running. Open
`https://www.kaggle.com/code/<owner>/<slug>` for mid-run progress. The full log
is available once the kernel ends.

**Latency is not cost.** A GPU kernel can sit in `QUEUED`/`RUNNING` briefly
before the script starts, but quota is charged only for the session.

## T4 notes

- Kaggle GPU kernels are 2× Tesla T4 (`sm_75`, 16 GB VRAM each).
- `src/assignment/llm.py` uses `torch.float16` on `cuda`, which fits `<4B`
  models (`Qwen/Qwen1.5-1.8B`, `Qwen/Qwen2.5-1.5B-Instruct`,
  `Qwen/Qwen2.5-3B-Instruct`) comfortably on a single T4.
- Keep `faiss-cpu` (not `faiss-gpu`) so pip does not conflict with Kaggle's
  CUDA/PyTorch runtime; `vietnamese-sbert` embeddings still run on CUDA.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `vn-legal-rag-data is not ready` | Run `data`; wait for `ready` |
| `vn-legal-rag-data not attached` | Dataset missing from kernel metadata; re-push `run` after `data` |
| Kernel `COMPLETE` but `watch` exits 1 | Read `output/kaggle/<name>/kjob_failed.txt` or `stage.log` |
| `ModuleNotFoundError` | Package missing from `REQS` in `kaggle_rag.py` / `kernel_job.py`; add it there |
| `Maximum batch GPU session count of 2 reached` | Kaggle allows 2 concurrent GPU kernels; wait for one to finish |
| 403 on push | Slug owned by someone else; rename with `--name` |
| Old `kaggle` lacks `quota` | `uv add --dev 'kaggle>=2.2'`; use `.venv/bin/kaggle` |

## Files

| File | Runs on | Purpose |
| --- | --- | --- |
| `scripts/kaggle_rag.py` | This machine | `data`, `run`, `watch`, `fetch`, `status`, `quota` |
| `scripts/kernel_job.py` | Kaggle kernel | Unpack code, link data, install deps, invoke `run_experiment.py` |
| `run_experiment.py` | Kaggle kernel | Entrypoint calling `assignment.cli:main` |
