# LaTeX Report Review — Action Items (Generated)

## Priority Legend
- **P0**: Content and Architectural Conflicts
- **P1**: Traceability and Structural Gaps
- **P2**: Formatting, Table Overflow, and Typography

## P0 — Architectural & Content Conflicts (Manual Verification Checkpoints)
- [ ] **Data Ownership Audit**: Confirm each entity and schema has exactly one writer service.
- [ ] **State Machine & Lifecycle Audit**: Verify device/entity status transitions are uniform between diagrams and text.
- [ ] **Latency / Replication Claims**: Ensure read replicas are not claimed to have zero replication lag.
- [ ] **Security Enforcement**: Check whether token/scope validation is uniformly defined at Gateway and Business layers.

## P1 — Structural & Traceability Gaps
- [ ] tab:progress_status

## P2 — Typography & LaTeX Formatting Polish
- [ ] Content/DataExploration.tex:3 Raw underscore in \texttt: '\subsection{Legal Document Corpus (\texttt{data/export\_1/})}'
- [ ] Content/DataExploration.tex:7 Raw underscore in \texttt: '\item \textbf{Document Length vs. Baseline Chunking}: \textbf{16,359} documents (\textbf{99.5\%}) exceed the baseline 2,000-character chunk size, motivating chunking. Indexing the full corpus with \texttt{chunk\_size=2000} and \texttt{chunk\_overlap=50} produced \textbf{176,504} chunks (768-dimensional embeddings, \texttt{517 MB} \texttt{index.faiss} and \texttt{440 MB} \texttt{index.pkl}).'
- [ ] Content/DataExploration.tex:15 Raw underscore in \texttt: '\item \textbf{Corpus-to-RES Coverage Gap}: Across the 2,745 Q\&A pairs, \textbf{315} unique \textit{Số hiệu VBPL} references appear, but only \textbf{8/315 (2.5\%)} match filenames in \texttt{data/export\_1/} (covering \textbf{51/2,745} pairs, or \textbf{1.9\%}). This mismatch explains why ungrounded or off-topic retrieval is a critical challenge.'
- [ ] Content/DataExploration.tex:16 Raw underscore in \texttt: '\item \textbf{Locked Stratified Subset (\texttt{data/eval\_subset\_100.csv})}: To avoid topic bias from taking the first 100 rows (which contain only 21 unique VBPL references), we locked a stratified random sample of \textbf{100} Q\&A pairs spanning \textbf{55} unique VBPL references for all experiments.'
- [ ] Content/Introduction.tex:7 Raw underscore in \texttt: '\item \textbf{Benchmark Rigor}: Quantitative evaluation must cover at least 100 Q\&A pairs from the RES dataset and demonstrate measurable improvements over the baseline across all required metrics (\texttt{Cosine\_Similarity}, \texttt{Jaccard\_Similarity}, \texttt{Token\_Overlap}, \texttt{BLEU\_Score}, and \texttt{ROUGE\_L}).'
- [ ] Content/Introduction.tex:13 Raw underscore in \texttt: '\item \texttt{config.py}: Centralizes dataset paths, default hyperparameters (\texttt{chunk\_size=2000}, \texttt{chunk\_overlap=50}, \texttt{top\_k=5}), and compute device selection.'
- [ ] Content/Introduction.tex:14 Raw underscore in \texttt: '\item \texttt{indexing.py} \& \texttt{embeddings.py}: Loads UTF-8 legal text files, splits them with \texttt{RecursiveCharacterTextSplitter}, and builds/loads the FAISS vector store using \texttt{keepitreal/vietnamese-sbert} (768-dim). During full-corpus indexing, a double-embedding bug in \texttt{build\_faiss\_index} was resolved by switching to \texttt{FAISS.from\_embeddings} and \texttt{add\_embeddings}, halving indexing time.'
- [ ] Content/Introduction.tex:16 Raw underscore in \texttt: '\item \texttt{llm.py}: Loads local HuggingFace Causal LMs in \texttt{float16} on MPS/CUDA and provides \texttt{format\_baseline\_prompt} and ChatML \texttt{format\_instruct\_prompt}, plus configurable \texttt{repetition\_penalty} and \texttt{pad\_token\_id}.'
- [ ] Content/Introduction.tex:17 Raw underscore in \texttt: '\item \texttt{metrics.py} \& \texttt{evaluate.py}: Computes all five assignment metrics plus \texttt{Containment}, logs \texttt{retrieved\_sources} for error analysis, and autosaves results to \texttt{results/*.csv}.'
- [ ] Content/Introduction.tex:18 Raw underscore in \texttt: '\item \texttt{cli.py} \& \texttt{run\_experiment.py}: Provides a unified CLI runner (\texttt{--build-index}, \texttt{--retriever}, \texttt{--llm}, \texttt{--prompt}, \texttt{--eval-csv}, \texttt{--sample}). Includes macOS OpenMP runtime guards (\texttt{KMP\_DUPLICATE\_LIB\_OK=TRUE}, \texttt{OMP\_NUM\_THREADS=1}, \texttt{faiss.omp\_set\_num\_threads(1)}) to prevent \texttt{torch}/\texttt{faiss-cpu} \texttt{libomp.dylib} collisions.'
- [ ] Content/BaselineAnalysis.tex:14 Raw underscore in \texttt: '\texttt{Cosine\_Similarity}  & \textbf{0.5894} & 0.1568 & 0.6124 & 0.1584 & 0.8578 \\'
- [ ] Content/BaselineAnalysis.tex:15 Raw underscore in \texttt: '\texttt{Jaccard\_Similarity} & \textbf{0.1643} & 0.0693 & 0.1584 & 0.0000 & 0.3438 \\'
- [ ] Content/BaselineAnalysis.tex:16 Raw underscore in \texttt: '\texttt{Token\_Overlap}      & \textbf{0.2103} & 0.1348 & 0.1875 & 0.0000 & 0.6699 \\'
- [ ] Content/BaselineAnalysis.tex:17 Raw underscore in \texttt: '\texttt{BLEU\_Score}         & \textbf{0.1404} & 0.1122 & 0.1343 & 0.0000 & 0.4438 \\'
- [ ] Content/BaselineAnalysis.tex:18 Raw underscore in \texttt: '\texttt{ROUGE\_L}            & \textbf{0.1713} & 0.0832 & 0.1583 & 0.0000 & 0.4667 \\'
- [ ] Content/BaselineAnalysis.tex:29 Raw underscore in \texttt: '\item \textbf{Corpus Coverage and Off-Topic Retrieval}: While 100/100 subset questions cite a target \textit{Số hiệu VBPL}, only \textbf{5/100} have matching VBPL codes in \texttt{data/export\_1/} filenames, and top-5 dense retrieval hit only \textbf{2/5} of those in-corpus targets. Off-topic context (e.g., \texttt{idx=71} retrieving death/survivor benefits for a savings-book age query) leads to irrelevant or fabricated answers (\texttt{idx=78} inventing monthly capital adequacy percentages).'
- [ ] Content/Improvements.tex:18 Raw underscore in \texttt: '\texttt{Cosine\_Similarity}  & 0.5645 & \textbf{0.7390} & 0.7315 & \textbf{+0.1746} & +0.1670 \\'
- [ ] Content/Improvements.tex:19 Raw underscore in \texttt: '\texttt{Jaccard\_Similarity} & 0.1582 & \textbf{0.2509} & 0.2321 & \textbf{+0.0927} & +0.0739 \\'
- [ ] Content/Improvements.tex:20 Raw underscore in \texttt: '\texttt{Token\_Overlap}      & 0.2109 & \textbf{0.3025} & 0.2864 & \textbf{+0.0916} & +0.0755 \\'
- [ ] Content/Improvements.tex:21 Raw underscore in \texttt: '\texttt{BLEU\_Score}         & 0.1319 & \textbf{0.2297} & 0.1958 & \textbf{+0.0978} & +0.0639 \\'
- [ ] ... and 9 more formatting warnings.
