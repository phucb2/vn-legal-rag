# Vietnamese Legal RAG System

This repository contains the environment, code, notebooks, and evaluation pipeline for the **Retrieval-Augmented Generation (RAG) Law Chatbot Assignment**.

---

## 🚀 Environment Setup (using `uv`)

This project uses [`uv`](https://github.com/astral-sh/uv) to manage Python dependencies, virtual environments, and reproducible execution.

### 1. Requirements
- Python 3.12 (managed by `uv`)
- Hardware acceleration: Auto-detected (`mps` on Apple Silicon Mac, `cuda` on Nvidia GPU, or `cpu`).

### 2. Quick Install
The environment has been initialized in `.venv` with all necessary packages (`torch`, `transformers`, `sentence-transformers`, `langchain`, `faiss-cpu`, `rank-bm25`, `pandas`, `ipykernel`, etc.):

```bash
# Sync or reinstall environment anytime
uv sync
```

### 3. Jupyter Notebook Kernel
A dedicated Jupyter kernel named **`Python (assignment - uv)`** is registered.
When opening any `.ipynb` file in VS Code or Jupyter:
1. Click **Select Kernel** in the top right.
2. Choose **Python Environments...** -> **Python (assignment - uv)** (or `.venv/bin/python`).

---

## 📁 Repository Structure

```text
.
├── Baseline.ipynb          # Original baseline notebook (now dual-compatible: local + Colab)
├── Experimentation.ipynb   # Interactive workbench for experimenting with RAG improvements
├── run_experiment.py       # CLI runner for fast, reproducible experiments
├── pyproject.toml          # Project metadata & dependencies managed by uv
├── uv.lock                 # Pinned reproducible lockfile
├── data/
│   ├── Dataset.zip         # Raw legal corpus archive
│   ├── export_1/           # Extracted 16,400+ legal text documents
│   └── res.csv             # Evaluation QA dataset (2,745 question-answer pairs)
├── faiss_db/               # Stored FAISS index files (generated during indexing)
├── results/                # Experiment metrics and generated predictions (CSV)
├── scripts/                # Local interactive review & debug tools
│   ├── browse_qa.py        # Q&A, reference VBPL, and results browser (port 8770)
│   └── browse_qa.html      # Single-file UI for browse_qa.py
├── src/assignment/         # Modular Python codebase
│   ├── config.py           # Paths, model defaults, and device auto-detection
│   ├── embeddings.py       # Embedding wrappers (Vietnamese-SBERT, etc.)
│   ├── indexing.py         # Document chunking, batch embedding, and FAISS persistence
│   ├── retrievers.py       # Dense (FAISS), BM25 (Lexical), and Hybrid (RRF) retrievers
│   ├── llm.py              # LLM loaders (Qwen models) and prompt templates
│   ├── metrics.py          # Exact assignment metrics (Cosine, Jaccard, Token Overlap, BLEU, ROUGE-L)
│   ├── evaluate.py         # Evaluation loop with progress bar and checkpoint autosave
│   └── cli.py              # CLI argument parsing
└── report/                 # Assignment write-up materials
```

---

## 🧪 Experimentation Workflow

You have two convenient ways to experiment:

### Option A: Interactive Notebooks
- **[Baseline.ipynb](file:///Users/phucb/Developer/repos/llm-course/assignment/Baseline.ipynb)**:
  - Cleaned and enhanced to run out-of-the-box locally without hardcoded `/content/` path crashes or CUDA requirements.
  - Automatically falls back to Colab mode if uploaded to Google Drive.
  - Includes a `SAMPLE_SIZE` switch (e.g. 10 or 20 questions) so you can test quickly before running all 2,745 rows.
- **[Experimentation.ipynb](file:///Users/phucb/Developer/repos/llm-course/assignment/Experimentation.ipynb)**:
  - Compare Dense FAISS vs. BM25 vs. Hybrid Retriever.
  - Inspect retrieved chunks, prompt formulation, and generated answers side-by-side.
  - Run comparative benchmarks on a subset and view scoring metrics.

---

### Option B: CLI Experiment Runner (`run_experiment.py`)

Run quick, reproducible experiments directly from the terminal:

```bash
# 1. Build full FAISS index from data/export_1 (16,439 documents -> 176,504 chunks)
uv run run_experiment.py --build-index --sample 0

# 2. Run Baseline (Dense + Qwen1.5-1.8B + baseline prompt) on locked 100-pair subset
uv run run_experiment.py --retriever dense --llm Qwen/Qwen1.5-1.8B --prompt baseline \
  --eval-csv data/eval_subset_100.csv --sample -1 --output baseline_dense_Qwen1.5-1.8B_n100.csv

# 3. Run Improved Hybrid RRF + Qwen2.5-1.5B-Instruct on locked 100-pair subset
uv run run_experiment.py --retriever hybrid --llm Qwen/Qwen2.5-1.5B-Instruct --prompt instruct \
  --repetition-penalty 1.15 --eval-csv data/eval_subset_100.csv --sample -1 \
  --output exp006_final_hybrid_Qwen2.5-1.5B-Instruct_n100.csv

# 4. Optional: Legal-structure chunking & CrossEncoder reranking
uv run run_experiment.py --build-index --chunk-strategy legal --index-dir faiss_db_legal --sample 0
uv run run_experiment.py --retriever hybrid --reranker cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 \
  --fetch-k 20 --llm Qwen/Qwen2.5-1.5B-Instruct --prompt instruct --repetition-penalty 1.15 \
  --eval-csv data/eval_subset_100.csv --sample 25
```

All evaluation runs are saved to `results/<output_name>.csv` with periodic checkpointing so you never lose progress if interrupted.

---

## 💡 Recommended RAG Improvements for High Scores

According to the grading rubric, you are evaluated on **Improvements compared to baseline (3 pts)** and **Report (5 pts)**:

1. **Hybrid Retrieval (Dense + BM25)**:
   - *Why*: Pure dense search often misses exact statute identifiers (e.g., `Điều 11 Thông tư 50/2024/TT-NHNN`). BM25 excels at finding exact statute and decree numbers.
   - *Implementation*: Provided in `src/assignment/retrievers.py` (`HybridRetriever`).
2. **Model Upgrade (< 4B Parameters)**:
   - Baseline uses `Qwen/Qwen1.5-1.8B`.
   - You can easily switch to `Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen2.5-3B-Instruct` (both under the 4B parameter limit), which have dramatically better Vietnamese syntax, instruction following, and reasoning capabilities.
3. **Domain-Specific Chunking**:
   - Instead of fixed 2000-character windows, chunk documents by legal units (e.g., splitting on `Điều <number>` or chapters).
4. **Prompt Engineering**:
   - Instruct the LLM to explicitly cite the legal basis (`Căn cứ theo Điều...`) before stating the answer, matching the ground-truth format in `res.csv`.

