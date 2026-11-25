# Experiment Notes — Vietnamese Law RAG

Structured log of RAG experiments evaluated on the locked 100-pair stratified benchmark (`data/eval_subset_100.csv`).

## Experiment Index

| ID | Date | Description | Cosine | ROUGE-L | BLEU | Status |
|---|---|---|---:|---:|---:|---|
| [EXP-001](#exp-001-full-faiss-index--baseline-rag-benchmark-n--100) | 2026-11-14 | Baseline (`dense` + `Qwen/Qwen1.5-1.8B` + `baseline` prompt, `n=100`) | 0.5894 | 0.1713 | 0.1404 | Completed |
| [EXP-002](#exp-002-instruction-tuned-llm--instruct-prompt-n--25-quick-subset) | 2026-11-14 | `dense` + `Qwen/Qwen2.5-1.5B-Instruct` + `instruct` prompt (`n=25`) | 0.7390 | 0.2089 | 0.2297 | Completed |
| [EXP-003](#exp-003-qwen25-3b-instruct-vs-15b-instruct-n--25-quick-subset) | 2026-11-14 | `dense` + `Qwen/Qwen2.5-3B-Instruct` + `instruct` prompt (`n=25`) | 0.7315 | 0.1904 | 0.1958 | Completed |
| [EXP-004](#exp-004-full-corpus-hybrid-rrf-retrieval-n--25-quick-subset) | 2026-11-14 | `hybrid` (Dense+BM25 RRF) + `Qwen/Qwen2.5-1.5B-Instruct` (`n=25`) | 0.7487 | 0.2037 | 0.2100 | Completed |
| [EXP-005](#exp-005-hybrid-rrf--crossencoder-reranking-n--25-quick-subset) | 2026-11-14 | `hybrid` + `mmarco-mMiniLMv2` reranker + `Qwen2.5-1.5B-Instruct` (`n=25`) | 0.7249 | 0.1983 | 0.2184 | Completed |
| [EXP-006](#exp-006-full-benchmark-hybrid-rrf--qwen25-15b-instruct-n--100) | 2026-11-14 | **Final** `hybrid` + `Qwen/Qwen2.5-1.5B-Instruct` + `instruct` (`n=100`) | 0.7187 | 0.1980 | 0.1877 | Completed |
| [EXP-007](#exp-007-prompt-engineering-ablation--structured-prompt-n--25) | 2026-11-14 | `hybrid` + `Qwen2.5-1.5B-Instruct` + `structured` prompt (`n=25`) | 0.6888 | 0.1532 | 0.1364 | Completed |
| [EXP-008](#exp-008-prompt-engineering-ablation--strict_cite-prompt-n--25) | 2026-11-14 | `hybrid` + `Qwen2.5-1.5B-Instruct` + `strict_cite` prompt (`n=25`) | 0.7104 | 0.1802 | 0.1797 | Completed |

---

## EXP-001: Full FAISS Index & Baseline RAG Benchmark (n = 100)

- **Date**: 2026-11-14
- **Status**: Completed
- **Baseline / Parent**: `N/A` (Initial Full-Corpus Baseline)
- **Hypothesis / Goal**: Establish reproducible baseline scores across all 16,439 legal documents on the locked 100-pair stratified subset (`data/eval_subset_100.csv`) and diagnose primary retrieval and generation failure modes.

### 1. Configuration & Reproducibility
- **Commands**:
  ```bash
  # 1. Build full FAISS index across all 16,439 documents
  .venv/bin/python run_experiment.py --build-index --sample 0

  # 2. Run baseline evaluation on locked 100-pair subset
  .venv/bin/python run_experiment.py \
    --retriever dense \
    --llm Qwen/Qwen1.5-1.8B \
    --prompt baseline \
    --eval-csv data/eval_subset_100.csv \
    --sample -1 \
    --output baseline_dense_Qwen1.5-1.8B_n100.csv
  ```
- **Dataset / Eval Subset**: [eval_subset_100.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/data/eval_subset_100.csv) (`n = 100` stratified Q&A pairs from `res.csv`)
- **Corpus / Index**: `faiss_db/` built from `16,439` `.txt` files in `data/export_1/` → `176,504` chunks (`RecursiveCharacterTextSplitter`, `chunk_size=2000`, `chunk_overlap=50`, dim `768`, `517 MB` `index.faiss`, `440 MB` `index.pkl`)
- **Retriever**: `DenseRetriever` (`keepitreal/vietnamese-sbert`, `k = 5`)
- **Generator / Prompt**: `Qwen/Qwen1.5-1.8B` (`float16`, greedy decoding `temperature=0.0`, `max_new_tokens=256`, `baseline` prompt)
- **Device / Runtime**: `mps` | Indexing: `29m 49s` (`345` batches of `512`) | Evaluation: `9m 13s` (`~5.53s/question`)

### 2. Quantitative Results
| Metric | Mean | Std | Median | Min | Max | Δ vs Baseline |
|---|---:|---:|---:|---:|---:|---:|
| `Cosine_Similarity` | **0.5894** | 0.1568 | 0.6124 | 0.1584 | 0.8578 | — |
| `Jaccard_Similarity` | **0.1643** | 0.0693 | 0.1584 | 0.0000 | 0.3438 | — |
| `Token_Overlap` | **0.2103** | 0.1348 | 0.1875 | 0.0000 | 0.6699 | — |
| `BLEU_Score` | **0.1404** | 0.1122 | 0.1343 | 0.0000 | 0.4438 | — |
| `ROUGE_L` | **0.1713** | 0.0832 | 0.1583 | 0.0000 | 0.4667 | — |
| `Containment` | **0.0000** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |

- **Output File**: [baseline_dense_Qwen1.5-1.8B_n100.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/results/baseline_dense_Qwen1.5-1.8B_n100.csv)
- **Prediction Length**: Mean `732.4` chars vs Ground Truth Mean `1,493.3` chars (`0/100` empty `<30` chars).

### 3. Qualitative Error Analysis
- **Degenerate Repetition Loops (`77/100`)**: Base `Qwen/Qwen1.5-1.8B` with greedy decoding and no repetition penalty repeats 4-grams ≥3 times in 77% of predictions.
  - *Examples*: `idx=1` loops `- Các ngành công nghiệp liên quan`; `idx=45`, `idx=24`, and `idx=51` (highest `ROUGE_L` scores `0.4667`, `0.4429`, `0.3650`) achieve high lexical overlap primarily by echoing the question string repeatedly.
- **Prompt Leakage & Multilingual Drift (`47/100`)**: Base completion model echoes prompt delimiters (`Câu hỏi:`, `Ngữ cảnh:`, `Trả lời:`) or hallucinates chat-role markers (`system`/`user`/`assistant`) and drifts into Chinese/Finnish (`idx=43`: `请判断以下内容的语言类型 Kuinka monta kertaa...`, `Cosine=0.1584`).
- **Corpus Coverage & Off-Topic Retrieval**:
  - All `100/100` questions in `eval_subset_100.csv` cite a `Số hiệu VBPL (Trích xuất)`, but only **`5/100`** have matching VBPL codes in `data/export_1/` filenames.
  - Top-5 dense retrieval only hit **`2/5`** of those in-corpus targets.
  - *Examples*: `idx=1` (asking about `Nghị định 95/2025/NĐ-CP`) retrieves unrelated provincial/labor docs (`1501_QĐ-LĐTBXH.txt`, `84_KH-UBND_1.txt`, etc.); `idx=71` (savings-book age under `Thông tư 48/2018/TT-NHNN`) retrieves death/survivor benefit docs (`108_QĐ-LĐTBXH.txt`).
- **Hallucinated Numerics (`idx=78`)**: When retrieval misses `Luật Các tổ chức tín dụng 2024`, the model fabricates a monthly capital adequacy schedule (`2024.07.01 - 2024.07.31: 20%`, `25%`, `30%`, ...).
- **Low Refusal Rate (`6/100`)**: Only 6% of predictions state insufficient information despite 95%+ missing the exact target VBPL.

### 4. Key Takeaways & Code/Infra Notes
1. **Generation is the biggest immediate bottleneck**: Switching from base `Qwen/Qwen1.5-1.8B` to an instruction-tuned `<4B` model (e.g., `Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen2.5-3B-Instruct`) with `instruct` prompting and `repetition_penalty` should eliminate the 77% repetition loops and 47% prompt/language leakage.
2. **Retrieval & Chunking improvements needed**: Fixed 2,000-char chunking + dense-only retrieval misses 3/5 in-corpus VBPL targets; legal-structure chunking (by `Điều` / clause), full-corpus BM25/Hybrid (RRF), and cross-encoder reranking should improve grounding.
3. **Pipeline Fixes Applied**:
   - Fixed double-embedding in [indexing.py](file:///Users/phucb/Developer/repos/llm-course/assignment/src/assignment/indexing.py#L78-L89) (`FAISS.from_embeddings` / `add_embeddings`).
   - Fixed macOS `torch` + `faiss-cpu` OpenMP segfault (exit 139/134) in [run_experiment.py](file:///Users/phucb/Developer/repos/llm-course/assignment/run_experiment.py#L7-L10) and [indexing.py](file:///Users/phucb/Developer/repos/llm-course/assignment/src/assignment/indexing.py#L102-L106).
   - Added `--eval-csv` to [cli.py](file:///Users/phucb/Developer/repos/llm-course/assignment/src/assignment/cli.py#L31) and `retrieved_sources` logging to [evaluate.py](file:///Users/phucb/Developer/repos/llm-course/assignment/src/assignment/evaluate.py#L51-L72).

### 5. Next Steps
- [x] **EXP-002**: Benchmark instruction-tuned `<4B` LLM (`Qwen/Qwen2.5-1.5B-Instruct`) with `--prompt instruct` and `repetition_penalty=1.15` (completed on `n=25` quick subset).
- [ ] **EXP-003**: Remove the `1000`-doc BM25 cap in `cli.py`, test `HybridRetriever` (Dense + BM25 RRF) and legal structure-aware (`Điều`) chunking.
- [ ] **EXP-004**: Add cross-encoder reranking / relevance filtering before context assembly.

---

## EXP-002: Instruction-Tuned LLM + Instruct Prompt (n = 25 Quick Subset)

- **Date**: 2026-11-14
- **Status**: Completed
- **Baseline / Parent**: `EXP-001` (compared on identical first 25 questions, `idx 0..24`)
- **Hypothesis / Goal**: Replacing base `Qwen/Qwen1.5-1.8B` + `baseline` prompt with instruction-tuned `Qwen/Qwen2.5-1.5B-Instruct` + ChatML `instruct` prompt + `repetition_penalty=1.15` will eliminate prompt leakage and degenerate repetition loops, improving all semantic and lexical metrics.

### 1. Configuration & Reproducibility
- **Command**:
  ```bash
  .venv/bin/python run_experiment.py \
    --retriever dense \
    --llm Qwen/Qwen2.5-1.5B-Instruct \
    --prompt instruct \
    --repetition-penalty 1.15 \
    --eval-csv data/eval_subset_100.csv \
    --sample 25 \
    --output exp002_dense_Qwen2.5-1.5B-Instruct_n25.csv
  ```
- **Dataset / Eval Subset**: [eval_subset_100.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/data/eval_subset_100.csv) (`n = 25`, first 25 rows)
- **Corpus / Index**: `faiss_db/` (`176,504` chunks across `16,439` docs, unchanged from `EXP-001`)
- **Retriever**: `DenseRetriever` (`keepitreal/vietnamese-sbert`, `k = 5`)
- **Generator / Prompt**: `Qwen/Qwen2.5-1.5B-Instruct` (`float16`, `temperature=0.0`, `repetition_penalty=1.15`, `pad_token_id=eos_token_id`, `max_new_tokens=256`, `instruct` ChatML prompt)
- **Device / Runtime**: `mps` | `1m 37s` (`~3.89s/question`)

### 2. Quantitative Results (vs EXP-001 on same `n = 25` slice)
| Metric | Mean | Std | Median | Min | Max | Δ vs Baseline (`n=25`) |
|---|---:|---:|---:|---:|---:|---:|
| `Cosine_Similarity` | **0.7390** | 0.0800 | 0.7376 | 0.5446 | 0.8637 | **+0.1746** |
| `Jaccard_Similarity` | **0.2509** | 0.0520 | 0.2460 | 0.1648 | 0.3850 | **+0.0927** |
| `Token_Overlap` | **0.3025** | 0.1105 | 0.3249 | 0.1091 | 0.5652 | **+0.0916** |
| `BLEU_Score` | **0.2297** | 0.1188 | 0.2412 | 0.0335 | 0.4313 | **+0.0978** |
| `ROUGE_L` | **0.2089** | 0.0655 | 0.2085 | 0.1162 | 0.3406 | **+0.0366** |
| `Containment` | **0.0000** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 |

- **Output File**: [exp002_dense_Qwen2.5-1.5B-Instruct_n25.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/results/exp002_dense_Qwen2.5-1.5B-Instruct_n25.csv)

### 3. Qualitative Error Analysis
- **Prompt Leakage Eliminated (`0/25` vs `7/25` in baseline)**: ChatML `instruct` formatting + `pad_token_id=eos_token_id` completely removed `Câu hỏi:`/`Ngữ cảnh:` echoing and multilingual drift.
- **Structured Vietnamese Answers**: Outputs are well-formatted, numbered legal responses (e.g., `idx=0` achieves `Cosine=0.8637` listing education and major requirements clearly).
- **Remaining Retrieval/Grounding Bottleneck (`refusal=1/25`)**: When dense retrieval returns off-topic documents (`idx=1` asking about `Nghị định 95/2025/NĐ-CP`, `idx=24` retrieving `23/2021/NĐ-CP`), the model still answers using wrong-document or parametric knowledge (e.g., `idx=1` confuses Ngân hàng Phát triển Việt Nam with BIDV) instead of abstaining.

### 4. Key Takeaways & Code/Infra Notes
- Added `--repetition-penalty` to [llm.py](file:///Users/phucb/Developer/repos/llm-course/assignment/src/assignment/llm.py#L7-L44) and [cli.py](file:///Users/phucb/Developer/repos/llm-course/assignment/src/assignment/cli.py#L31).
- Switching to `Qwen/Qwen2.5-1.5B-Instruct` + `instruct` prompt yields a massive `+0.1746` Cosine Similarity gain in `<2` minutes on `n=25`.

### 5. Next Steps
- [ ] Run `EXP-002` on the full `n = 100` locked subset (or combine with `EXP-004` Hybrid/BM25 retrieval first, then run full `n = 100`).
- [x] Test `Qwen/Qwen2.5-3B-Instruct` (still `<4B` constraint) on `n = 25` to see if larger instruct capacity improves faithfulness/abstention (logged as `EXP-003`).

---

## EXP-003: Qwen2.5-3B-Instruct vs 1.5B-Instruct (n = 25 Quick Subset)

- **Date**: 2026-11-14
- **Status**: Completed
- **Baseline / Parent**: `EXP-001` (Baseline) & `EXP-002` (`Qwen/Qwen2.5-1.5B-Instruct`, same `n = 25` slice)
- **Hypothesis / Goal**: Scaling to `Qwen/Qwen2.5-3B-Instruct` (within `<4B` constraint) with the same `instruct` prompt and `repetition_penalty=1.15` will improve instruction adherence and faithful abstention when retrieved context is off-topic.

### 1. Configuration & Reproducibility
- **Command**:
  ```bash
  .venv/bin/python run_experiment.py \
    --retriever dense \
    --llm Qwen/Qwen2.5-3B-Instruct \
    --prompt instruct \
    --repetition-penalty 1.15 \
    --eval-csv data/eval_subset_100.csv \
    --sample 25 \
    --output exp003_dense_Qwen2.5-3B-Instruct_n25.csv
  ```
- **Dataset / Eval Subset**: [eval_subset_100.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/data/eval_subset_100.csv) (`n = 25`, first 25 rows)
- **Corpus / Index**: `faiss_db/` (`176,504` chunks across `16,439` docs, unchanged)
- **Retriever**: `DenseRetriever` (`keepitreal/vietnamese-sbert`, `k = 5`)
- **Generator / Prompt**: `Qwen/Qwen2.5-3B-Instruct` (`float16`, `temperature=0.0`, `repetition_penalty=1.15`, `pad_token_id=eos_token_id`, `max_new_tokens=256`, `instruct` ChatML prompt)
- **Device / Runtime**: `mps` | `2m 44s` (`~6.59s/question`)

### 2. Quantitative Results (vs EXP-001 & EXP-002 on same `n = 25` slice)
| Metric | Mean | Std | Median | Min | Max | Δ vs Baseline (`n=25`) | Δ vs 1.5B (`EXP-002`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cosine_Similarity` | **0.7315** | 0.0684 | 0.7155 | 0.6046 | 0.8454 | **+0.1670** | -0.0075 |
| `Jaccard_Similarity` | **0.2321** | 0.0570 | 0.2370 | 0.1375 | 0.3576 | **+0.0739** | -0.0188 |
| `Token_Overlap` | **0.2864** | 0.1184 | 0.2895 | 0.0856 | 0.4720 | **+0.0755** | -0.0161 |
| `BLEU_Score` | **0.1958** | 0.1195 | 0.1993 | 0.0040 | 0.3952 | **+0.0639** | -0.0339 |
| `ROUGE_L` | **0.1904** | 0.0490 | 0.1935 | 0.0988 | 0.2671 | **+0.0181** | -0.0185 |
| `Containment` | **0.0000** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | +0.0000 |

- **Output File**: [exp003_dense_Qwen2.5-3B-Instruct_n25.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/results/exp003_dense_Qwen2.5-3B-Instruct_n25.csv)

### 3. Qualitative Error Analysis
- **Higher Faithful Abstention (`10/25` vs `1/25` in `1.5B-Instruct`)**: `3B-Instruct` strictly follows the system prompt to abstain when retrieved context lacks the answer (e.g., `idx=24` correctly notes the retrieved `dịch vụ việc làm` document does not cover `dịch vụ trung gian thanh toán`). This lowers lexical overlap (`BLEU`/`ROUGE-L`) on missed-retrieval queries compared to `1.5B-Instruct` guessing from parametric memory, while improving worst-case floor (`min Cosine=0.6046` vs `0.5446`).
- **Residual Hallucination (`idx=1`)**: On `idx=1`, `3B-Instruct` still hallucinates a specific quote from `Nghị định 95/2025/NĐ-CP` when the target document is absent from context.

### 4. Key Takeaways & Code/Infra Notes
- **Retrieval is now the #1 bottleneck**: `3B-Instruct` abstains `10/25` times because `DenseRetriever` (`keepitreal/vietnamese-sbert`, 2,000-char chunks) fails to surface the right legal articles.
- `1.5B-Instruct` is `~1.7x` faster (`3.89s/q` vs `6.59s/q`) and slightly higher on lexical metrics, while `3B-Instruct` is more faithful when context is missing.

### 5. Next Steps
- [x] **EXP-004**: Remove the `1000`-doc BM25 cap in `cli.py` and test `HybridRetriever` (Dense + BM25 RRF) on `n = 25` (`EXP-004`), CrossEncoder reranking (`EXP-005`), and full `n = 100` evaluation (`EXP-006`).

---

## EXP-004: Full-Corpus Hybrid RRF Retrieval (n = 25 Quick Subset)

- **Date**: 2026-11-14
- **Status**: Completed
- **Baseline / Parent**: `EXP-002` (Dense-only `Qwen/Qwen2.5-1.5B-Instruct`, same `n = 25` slice)
- **Hypothesis / Goal**: Removing the `1,000`-doc BM25 cap and building `BM25Retriever` over all `176,504` chunks in the FAISS docstore (`HybridRetriever` with RRF) will capture exact legal keywords and improve semantic grounding over dense-only retrieval.

### 1. Configuration & Reproducibility
- **Command**:
  ```bash
  .venv/bin/python run_experiment.py \
    --retriever hybrid \
    --llm Qwen/Qwen2.5-1.5B-Instruct \
    --prompt instruct \
    --repetition-penalty 1.15 \
    --eval-csv data/eval_subset_100.csv \
    --sample 25 \
    --output exp004_hybrid_Qwen2.5-1.5B-Instruct_n25.csv
  ```
- **Dataset / Eval Subset**: [eval_subset_100.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/data/eval_subset_100.csv) (`n = 25`)
- **Retriever**: `HybridRetriever` (`DenseRetriever` + full-corpus `BM25Retriever` over `176,504` chunks, RRF `k = 5`)
- **Generator / Prompt**: `Qwen/Qwen2.5-1.5B-Instruct`, `instruct` prompt, `repetition_penalty=1.15`
- **Device / Runtime**: `mps` | `1m 48s` (`~4.32s/question`; BM25 index build `~8.6s`)

### 2. Quantitative Results (vs EXP-002 Dense-only & EXP-001 Baseline on `n = 25`)
| Metric | Mean | Δ vs Baseline (`n=25`) | Δ vs Dense (`EXP-002`) |
|---|---:|---:|---:|
| `Cosine_Similarity` | **0.7487** | **+0.1842** | **+0.0097** |
| `Jaccard_Similarity` | 0.2452 | **+0.0870** | -0.0057 |
| `Token_Overlap` | 0.2934 | **+0.0825** | -0.0091 |
| `BLEU_Score` | 0.2100 | **+0.0781** | -0.0197 |
| `ROUGE_L` | 0.2037 | **+0.0314** | -0.0052 |

- **Output File**: [exp004_hybrid_Qwen2.5-1.5B-Instruct_n25.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/results/exp004_hybrid_Qwen2.5-1.5B-Instruct_n25.csv)

---

## EXP-005: Hybrid RRF + CrossEncoder Reranking (n = 25 Quick Subset)

- **Date**: 2026-11-14
- **Status**: Completed
- **Baseline / Parent**: `EXP-004` (`HybridRetriever` without reranking, `n = 25`)
- **Hypothesis / Goal**: Fetching `fetch_k = 20` candidates from `HybridRetriever`, deduplicating, and reranking with `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` to select top `k = 5` will improve lexical/topical precision.

### 1. Configuration & Reproducibility
- **Command**:
  ```bash
  .venv/bin/python run_experiment.py \
    --retriever hybrid \
    --reranker cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 \
    --fetch-k 20 \
    --llm Qwen/Qwen2.5-1.5B-Instruct \
    --prompt instruct \
    --repetition-penalty 1.15 \
    --eval-csv data/eval_subset_100.csv \
    --sample 25 \
    --output exp005_hybrid_rerank_Qwen2.5-1.5B-Instruct_n25.csv
  ```
- **Device / Runtime**: `mps` | `2m 03s` (`~4.96s/question`)

### 2. Quantitative Results (vs EXP-004 Hybrid without reranker on `n = 25`)
| Metric | Mean | Δ vs Baseline (`n=25`) | Δ vs Hybrid (`EXP-004`) |
|---|---:|---:|---:|
| `Cosine_Similarity` | 0.7249 | **+0.1604** | -0.0238 |
| `Jaccard_Similarity` | **0.2573** | **+0.0991** | **+0.0121** |
| `Token_Overlap` | 0.2982 | **+0.0873** | **+0.0048** |
| `BLEU_Score` | 0.2184 | **+0.0865** | **+0.0084** |
| `ROUGE_L` | 0.1983 | **+0.0260** | -0.0054 |

- **Output File**: [exp005_hybrid_rerank_Qwen2.5-1.5B-Instruct_n25.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/results/exp005_hybrid_rerank_Qwen2.5-1.5B-Instruct_n25.csv)
- **Takeaway**: `mmarco-mMiniLMv2` improved `Jaccard` (`+0.0121`) and `BLEU` (`+0.0084`) but slightly reduced `Cosine_Similarity` (`-0.0238`), so `EXP-004` (Hybrid RRF without cross-encoder) was selected for the full `n = 100` run.

---

## EXP-006: Full Benchmark — Hybrid RRF + Qwen2.5-1.5B-Instruct (n = 100)

- **Date**: 2026-11-14
- **Status**: Completed
- **Baseline / Parent**: `EXP-001` (`n = 100` Baseline)
- **Hypothesis / Goal**: Confirm objective improvements across all evaluation metrics on the full locked 100-pair benchmark (`data/eval_subset_100.csv`).

### 1. Configuration & Reproducibility
- **Command**:
  ```bash
  .venv/bin/python run_experiment.py \
    --retriever hybrid \
    --llm Qwen/Qwen2.5-1.5B-Instruct \
    --prompt instruct \
    --repetition-penalty 1.15 \
    --eval-csv data/eval_subset_100.csv \
    --sample -1 \
    --output exp006_final_hybrid_Qwen2.5-1.5B-Instruct_n100.csv
  ```
- **Dataset / Eval Subset**: [eval_subset_100.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/data/eval_subset_100.csv) (`n = 100`)
- **Device / Runtime**: `mps` | `7m 46s` (`~4.66s/question`)

### 2. Quantitative Results (vs EXP-001 Baseline on full `n = 100`)
| Metric | Mean | Std | Median | Min | Max | Δ vs Baseline (`n=100`) |
|---|---:|---:|---:|---:|---:|---:|
| `Cosine_Similarity` | **0.7187** | 0.0885 | 0.7334 | 0.4138 | 0.8517 | **+0.1292** |
| `Jaccard_Similarity` | **0.2411** | 0.0534 | 0.2442 | 0.0640 | 0.4250 | **+0.0769** |
| `Token_Overlap` | **0.2691** | 0.1118 | 0.2617 | 0.0711 | 0.6429 | **+0.0588** |
| `BLEU_Score` | **0.1877** | 0.1104 | 0.1922 | 0.0008 | 0.5392 | **+0.0474** |
| `ROUGE_L` | **0.1980** | 0.0630 | 0.1862 | 0.0655 | 0.4148 | **+0.0267** |
| `Containment` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 |

- **Output File**: [exp006_final_hybrid_Qwen2.5-1.5B-Instruct_n100.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/results/exp006_final_hybrid_Qwen2.5-1.5B-Instruct_n100.csv)

### 3. Qualitative Error Analysis & Takeaways
- **Prompt Leakage Eliminated**: `0/100` (down from `47/100` in `EXP-001`).
- **Worst-Case Floor Raised**: Minimum `Cosine_Similarity` rose from `0.1584` to `0.4138`, and mean prediction length stabilized at `722.9` chars without degenerate loops.
- **Corpus Coverage Ceiling**: In-corpus VBPL top-5 hit rate remained `2/5` (only `5/100` benchmark questions have matching VBPL codes in `data/export_1/` filenames).

### 4. Next Steps
- [x] Run representative qualitative demos in `Experimentation.ipynb` (Section 5 of `todo.md`).
- [x] Update the LaTeX report in `report/` with final `EXP-004`, `EXP-005`, and `EXP-006` results.

---

## EXP-007: Prompt Engineering Ablation — `structured` Prompt (n = 25)

- **Date**: 2026-11-14
- **Status**: Completed
- **Baseline / Parent**: `EXP-004` (`instruct` prompt, same `HybridRetriever` + `Qwen/Qwen2.5-1.5B-Instruct`, `n = 25`)
- **Hypothesis / Goal**: Enforcing RES-aligned formatting (*"Căn cứ theo..."* opening + bullet points) will improve statutory alignment and lexical overlap.

### 1. Configuration & Reproducibility
- **Command**:
  ```bash
  .venv/bin/python run_experiment.py --retriever hybrid --llm Qwen/Qwen2.5-1.5B-Instruct --prompt structured --repetition-penalty 1.15 --eval-csv data/eval_subset_100.csv --sample 25 --output exp007_hybrid_structured_Qwen2.5-1.5B-Instruct_n25.csv
  ```
- **Device / Runtime**: `mps` | `1m 48s` (`~4.34s/question`)

### 2. Quantitative & Qualitative Results (vs `EXP-004` `instruct` on `n = 25`)
| Metric | `instruct` (`EXP-004`) | `structured` (`EXP-007`) | Δ vs `instruct` |
|---|---:|---:|---:|
| `Cosine_Similarity` | **0.7487** | 0.6888 | -0.0599 |
| `Jaccard_Similarity` | 0.2452 | 0.2154 | -0.0298 |
| `Token_Overlap` | **0.2934** | 0.2233 | -0.0701 |
| `BLEU_Score` | **0.2100** | 0.1364 | -0.0736 |
| `ROUGE_L` | **0.2037** | 0.1532 | -0.0505 |

- **Behavior**: Citation openings jumped from `4/25` to `20/25`, but forcing a legal-citation opening even when retrieval missed the target law reduced refusals to `0/25` and hurt overall similarity.
- **Output File**: [exp007_hybrid_structured_Qwen2.5-1.5B-Instruct_n25.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/results/exp007_hybrid_structured_Qwen2.5-1.5B-Instruct_n25.csv)

---

## EXP-008: Prompt Engineering Ablation — `strict_cite` Prompt (n = 25)

- **Date**: 2026-11-14
- **Status**: Completed
- **Baseline / Parent**: `EXP-004` (`instruct` prompt, `n = 25`)
- **Hypothesis / Goal**: Forbidding ungrounded legal citations and enforcing explicit abstention will improve faithfulness and precision.

### 1. Configuration & Reproducibility
- **Command**:
  ```bash
  .venv/bin/python run_experiment.py --retriever hybrid --llm Qwen/Qwen2.5-1.5B-Instruct --prompt strict_cite --repetition-penalty 1.15 --eval-csv data/eval_subset_100.csv --sample 25 --output exp008_hybrid_strict_cite_Qwen2.5-1.5B-Instruct_n25.csv
  ```
- **Device / Runtime**: `mps` | `1m 51s` (`~4.47s/question`)

### 2. Quantitative & Qualitative Results (vs `EXP-004` `instruct` on `n = 25`)
| Metric | `instruct` (`EXP-004`) | `strict_cite` (`EXP-008`) | Δ vs `instruct` |
|---|---:|---:|---:|
| `Cosine_Similarity` | **0.7487** | 0.7104 | -0.0383 |
| `Jaccard_Similarity` | 0.2452 | **0.2474** | **+0.0022** |
| `Token_Overlap` | **0.2934** | 0.2627 | -0.0307 |
| `BLEU_Score` | **0.2100** | 0.1797 | -0.0303 |
| `ROUGE_L` | **0.2037** | 0.1802 | -0.0235 |

- **Behavior**: Achieved highest `Jaccard_Similarity` (`0.2474`) and `3x` higher faithful abstention (`3/25` vs `1/25`), confirming `instruct` (`EXP-004`) remains the best overall balance for `n = 100`.
- **Output File**: [exp008_hybrid_strict_cite_Qwen2.5-1.5B-Instruct_n25.csv](file:///Users/phucb/Developer/repos/llm-course/assignment/results/exp008_hybrid_strict_cite_Qwen2.5-1.5B-Instruct_n25.csv)

