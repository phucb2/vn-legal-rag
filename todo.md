# RAG Assignment: Building a Simple Law Chatbot — Todo List

> Status legend: `[x]` Done · `[ ]` *(Partial: ...)* Partially done · `[ ]` Not started

## 1. Environment & Data Setup
- [x] Access the provided Legal Documents corpus (`data/export_1/`, 16,439 `.txt` files), RES Q&A dataset (`data/res.csv`), and baseline notebook (`Baseline.ipynb`).
- [x] Set up the Python environment using `uv` (`pyproject.toml`, `uv.lock`, `.venv/`) with required packages (`torch`, `transformers`, `sentence-transformers`, `langchain`, `faiss-cpu`, `rank-bm25`, `pandas`, `ipykernel`) and auto-device detection (`cuda`/`mps`/`cpu`) in `src/assignment/config.py`.
- [x] Build modular pipeline and CLI runner (`src/assignment/` modules and `run_experiment.py`) to load documents, index, retrieve, generate, and evaluate.

## 2. Data Exploration & Understanding
- [x] Explore the Legal Documents corpus (`data/export_1/`): analyze document count, file structure, character/token length distribution, legal domains (e.g., civil, labor, administrative), issuing authorities, and common terminology (`Exploration.ipynb`).
- [x] Explore the RES Q&A dataset (`data/res.csv`): inspect schema, total number of Q&A pairs, question types, answer lengths, diversity, and difficulty (`Exploration.ipynb`).
- [x] Define and lock the evaluation subset from `res.csv` (minimum 100 Q&A pairs) and record the exact sample size for reporting (`data/eval_subset_100.csv`, 100 stratified pairs).
- [x] Summarize key dataset statistics, distributions, and insights to include in the report (`Exploration.ipynb` Section 5).

## 3. Baseline Execution & Benchmarking
- [x] Implement the evaluation pipeline for all assignment metrics in `src/assignment/metrics.py` (`Cosine_Similarity`, `Jaccard_Similarity`, `Token_Overlap`, `BLEU_Score`, `ROUGE_L`, plus `Containment`) and `src/assignment/evaluate.py`.
- [x] Build full FAISS index and run the baseline RAG pipeline on ≥100 Q&A pairs: rebuilt `faiss_db/` across all `16,439` documents (`176,504` chunks, `517 MB` `index.faiss`) and evaluated baseline (`dense` + `Qwen/Qwen1.5-1.8B` + `baseline` prompt) on `data/eval_subset_100.csv` -> `results/baseline_dense_Qwen1.5-1.8B_n100.csv`.
- [x] Record full baseline metric scores on the locked ≥100-pair subset and perform qualitative error analysis on baseline outputs (`Cosine_Similarity=0.5894`, `Jaccard_Similarity=0.1643`, `Token_Overlap=0.2103`, `BLEU_Score=0.1404`, `ROUGE_L=0.1713`; 77/100 repetition loops, 47/100 prompt leakage, 2/5 in-corpus VBPL retrieval hit rate).

## 4. RAG Pipeline Improvements & Experimentation
- [x] **Chunking & Corpus Processing**: Implemented `chunk_legal_documents` (splitting on `Chương`/`Điều` boundaries with `RecursiveCharacterTextSplitter` fallback for oversized articles) and `--chunk-strategy {fixed,legal}` + `--index-dir` in `src/assignment/indexing.py` and `cli.py`.
- [x] **Embedding & Retriever Optimization**: Removed the `1000`-doc BM25 cap in `cli.py` (building full-corpus `BM25Retriever` directly from the `176,504`-chunk FAISS docstore in `~8.6s`) and benchmarked `HybridRetriever` (Dense + BM25 RRF) in `EXP-004` (`Cosine=0.7487` on `n=25`) and `EXP-006` (`n=100`).
- [x] **Passage Selection, Ranking & Filtering**: Implemented `RerankingRetriever` (deduplication + `CrossEncoder` scoring + optional `min_score` filtering) in `src/assignment/retrievers.py` (`--reranker`, `--fetch-k` in `cli.py`) and benchmarked `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` in `EXP-005` (`Jaccard=0.2573` on `n=25`).
- [x] **LLM & Prompt Engineering**: Added `--repetition-penalty` (`1.15`) and `pad_token_id=eos_token_id` in `src/assignment/llm.py`/`cli.py`, and benchmarked `Qwen/Qwen2.5-1.5B-Instruct` (`EXP-002`: `Cosine=0.7390`, `ROUGE-L=0.2089`) and `Qwen/Qwen2.5-3B-Instruct` (`EXP-003`: `Cosine=0.7315`, `ROUGE-L=0.1904`) with `format_instruct_prompt` on `n=25` (`ExperimentNote.md`).
- [x] **Quantitative Evaluation**: Evaluated the improved pipeline (`EXP-006`: `hybrid` + `Qwen/Qwen2.5-1.5B-Instruct` + `instruct` prompt) on all `100` pairs of `data/eval_subset_100.csv` -> `results/exp006_final_hybrid_Qwen2.5-1.5B-Instruct_n100.csv`, achieving gains across every metric vs `EXP-001` (`Cosine +0.1292`, `Jaccard +0.0769`, `Token_Overlap +0.0588`, `BLEU +0.0474`, `ROUGE-L +0.0267`).

## 5. Demonstration Preparation
- [x] `Experimentation.ipynb` updated and executed end-to-end with a 5-question representative demo (`idx=[0, 12, 24, 45, 78]`) and `n = 100` benchmark comparison table (`EXP-001` vs `EXP-006`).
- [x] Tested scripts/notebooks end-to-end (`run_experiment.py`, `Experimentation.ipynb`, `Exploration.ipynb`) and updated reproducible run instructions in `README.md`.

## 6. Report Writing
- [x] Drafted **Data Exploration & Understanding** section (`report/Content/DataExploration.tex`) with corpus/RES stats and 3 highlight EDA figures (`report/graphics/eda_*.png`).
- [x] Drafted **Methodology & Improvements** section (`report/Content/Introduction.tex`, `report/Content/Improvements.tex`) covering Hybrid RRF, legal-structure chunking, CrossEncoder reranking, prompt engineering, and `<4B` LLM selection.
- [x] Presented **Experimental Results & Analysis** (`report/Content/BaselineAnalysis.tex`, `report/Content/Improvements.tex`) with `n = 100` baseline vs improved comparison tables and qualitative error analysis.
- [x] Reviewed **Format & Clarity** and compiled `report/output/report.pdf` (`13 pages`, `0` errors).

## 7. Final Verification & Delivery
- [x] Verified all assignment constraints (`Qwen2.5-1.5B-Instruct` `<4B` parameters, `100` RES Q&A pairs evaluated in `EXP-001` & `EXP-006`, measurable gains across all 5 metrics).
- [x] Performed final clean run of `Experimentation.ipynb` and `report/output/report.pdf` and confirmed outputs match `ExperimentNote.md`.
- [x] Deliverables ready in workspace (`src/assignment/`, `run_experiment.py`, `Exploration.ipynb`, `Experimentation.ipynb`, `README.md`, `ExperimentNote.md`, `results/`, and `report/output/report.pdf`).
- [ ] Run full-dataset (`2,745`-pair `res.csv`) evaluation for Table 4.1 (`Qwen2.5-1.5B-Instruct` & `Qwen2.5-3B-Instruct`) when compute budget allows.
- [ ] Submit the completed assignment deliverables.

## 8. Future Chunking Experiments & Latency Notes (2026-11-25)
- **Measured Runtime (`mps`)**:
  - **Indexing (estimated from 100-doc / 512-chunk sample)**: `96.0 chunks/s` → `~30.7 min` for `176,504` chunks (consistent with `29m 49s` actual in `EXP-001`; BM25 build `~8.6 s`).
  - **Inference (3-query live benchmark, `faiss_db` + `Qwen/Qwen2.5-1.5B-Instruct`)**: `49.2 ms` mean dense retrieval (`18.6–103.4 ms`) + `3.55 s` mean LLM generation (`3.16–4.28 s`) = **`3.60 s/query`** (`~4.66 s/query` end-to-end with Hybrid RRF + metrics in `EXP-006`).
- **Candidate Chunking Improvements to Try**:
  - [ ] **Contextual Header Prepending**: Prepend `[Số hiệu VBPL | Tên văn bản | Chương | Điều]` to each chunk before embedding to prevent orphan clauses and boost BM25/dense recall.
  - [ ] **Parent–Child (Small-to-Big) + Token-Aware Chunking**: Index smaller *Khoản*-level child chunks (`~800–1,000` chars, within `vietnamese-sbert`'s 256-token limit to avoid truncation) while returning the full parent *Điều* (`~2,000` chars) to the LLM.
  - [ ] *(Low priority)* Semantic / LLM-proposition chunking (estimated too slow locally vs explicit *Chương*/*Điều* structure).
