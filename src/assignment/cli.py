import argparse
import sys
from pathlib import Path
from rich.console import Console

from .config import (
    DOCUMENTS_PATH,
    EVAL_CSV_PATH,
    FAISS_DIR,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_RERANKER_BATCH_SIZE,
    get_device
)
from .embeddings import get_embedding_model
from .indexing import (
    load_text_documents,
    chunk_documents,
    chunk_legal_documents,
    build_faiss_index,
    load_faiss_index
)
from .retrievers import DenseRetriever, BM25Retriever, HybridRetriever, RerankingRetriever
from .llm import (
    load_generator_pipeline,
    format_baseline_prompt,
    format_instruct_prompt,
    format_structured_prompt,
    format_strict_cite_prompt,
)
from .evaluate import run_evaluation

console = Console()

def main():
    parser = argparse.ArgumentParser(description="Vietnamese Law RAG Experiment Runner")
    parser.add_argument("--build-index", action="store_true", help="Build FAISS index from documents")
    parser.add_argument("--doc-limit", type=int, default=None, help="Limit number of documents to index (for quick testing)")
    parser.add_argument("--retriever", choices=["dense", "bm25", "hybrid"], default="dense", help="Retriever type")
    parser.add_argument("--sample", type=int, default=10, help="Number of questions to evaluate (-1 for full dataset)")
    parser.add_argument("--llm", type=str, default=DEFAULT_LLM_MODEL, help="LLM model ID on HuggingFace")
    parser.add_argument("--emb", type=str, default=DEFAULT_EMBEDDING_MODEL, help="Embedding model ID")
    parser.add_argument("--k", type=int, default=5, help="Number of context passages to retrieve")
    parser.add_argument("--chunk-strategy", choices=["fixed", "legal"], default="fixed", help="Document chunking strategy")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Max characters per chunk")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="Overlapping characters between chunks")
    parser.add_argument("--index-dir", type=str, default=str(FAISS_DIR), help="Directory for FAISS index")
    parser.add_argument("--reranker", type=str, default=None, help="Optional reranker model ID (CrossEncoder or Qwen3-Reranker)")
    parser.add_argument("--fetch-k", type=int, default=20, help="Number of candidates to fetch before reranking")
    parser.add_argument("--min-score", type=float, default=None, help="Optional minimum reranker score threshold (falls back to top-k if none pass)")
    parser.add_argument("--reranker-batch-size", type=int, default=DEFAULT_RERANKER_BATCH_SIZE, help="Batch size for reranker inference")
    parser.add_argument("--reranker-max-length", type=int, default=None, help="Optional max token length for reranker (query, document) pairs")
    parser.add_argument("--reranker-backend", choices=["auto", "cross-encoder", "qwen3"], default="auto", help="Reranker scoring backend")
    parser.add_argument("--prompt", choices=["baseline", "instruct", "structured", "strict_cite"], default="baseline", help="Prompt template style")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty for generation")
    parser.add_argument("--eval-csv", type=str, default=str(EVAL_CSV_PATH), help="Path to evaluation Q&A CSV")
    parser.add_argument("--output", type=str, default=None, help="Output CSV filename in results/")

    args = parser.parse_args()

    device = get_device()
    console.print(f"[bold green]Starting RAG Runner[/bold green] (Device: [bold yellow]{device}[/bold yellow])")

    index_dir = Path(args.index_dir)
    chunk_fn = chunk_legal_documents if args.chunk_strategy == "legal" else chunk_documents

    # Step 1: Indexing if requested
    if args.build_index:
        console.print(f"[cyan]Loading documents from {DOCUMENTS_PATH}...[/cyan]")
        docs = load_text_documents(DOCUMENTS_PATH, limit=args.doc_limit)
        console.print(f"[cyan]Splitting {len(docs)} documents into chunks ({args.chunk_strategy})...[/cyan]")
        chunks = chunk_fn(docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        console.print(f"[cyan]Building FAISS index with {len(chunks)} chunks...[/cyan]")
        build_faiss_index(chunks, embedding_model_name=args.emb, output_dir=index_dir, device=device)
        console.print("[bold green]FAISS index build complete.[/bold green]")
        if args.sample == 0:
            return

    # Step 2: Initialize Embedding Model
    console.print(f"[cyan]Loading embedding model: {args.emb}...[/cyan]")
    emb_model = get_embedding_model(args.emb, device=device)

    # Step 3: Initialize Retriever
    vectorstore = None
    if args.retriever in ("dense", "hybrid"):
        if not (index_dir / "index.faiss").exists():
            console.print(f"[yellow]FAISS index not found at {index_dir}. Automatically building index from documents...[/yellow]")
            docs = load_text_documents(DOCUMENTS_PATH, limit=args.doc_limit)
            chunks = chunk_fn(docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
            vectorstore = build_faiss_index(chunks, embedding_model_name=args.emb, output_dir=index_dir, device=device)
        else:
            console.print(f"[cyan]Loading FAISS index from {index_dir}...[/cyan]")
            vectorstore = load_faiss_index(index_dir, embedding_model_name=args.emb, device=device)
        dense_retriever = DenseRetriever(vectorstore, k=args.k)

    if args.retriever in ("bm25", "hybrid"):
        if vectorstore is not None and args.doc_limit is None:
            console.print("[cyan]Building full-corpus BM25 index from FAISS docstore...[/cyan]")
            chunks = list(vectorstore.docstore._dict.values())
        else:
            console.print(f"[cyan]Building BM25 corpus from {DOCUMENTS_PATH}...[/cyan]")
            docs = load_text_documents(DOCUMENTS_PATH, limit=args.doc_limit)
            chunks = chunk_fn(docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        bm25_retriever = BM25Retriever(chunks, k=args.k)

    if args.retriever == "dense":
        retriever = dense_retriever
    elif args.retriever == "bm25":
        retriever = bm25_retriever
    else:
        retriever = HybridRetriever(dense_retriever, bm25_retriever, k=args.k)

    if args.reranker:
        console.print(f"[cyan]Wrapping retriever with reranker: {args.reranker} (backend={args.reranker_backend})...[/cyan]")
        retriever = RerankingRetriever(
            base_retriever=retriever,
            model_name=args.reranker,
            k=args.k,
            fetch_k=args.fetch_k,
            min_score=args.min_score,
            device=device,
            batch_size=args.reranker_batch_size,
            max_length=args.reranker_max_length,
            backend=args.reranker_backend,
        )

    # Step 4: Initialize LLM
    console.print(f"[cyan]Loading generator LLM: {args.llm}...[/cyan]")
    llm = load_generator_pipeline(
        model_id=args.llm,
        repetition_penalty=args.repetition_penalty,
        device=device
    )

    # Step 5: Choose Prompt Formatter
    prompt_map = {
        "baseline": format_baseline_prompt,
        "instruct": format_instruct_prompt,
        "structured": format_structured_prompt,
        "strict_cite": format_strict_cite_prompt,
    }
    prompt_fn = prompt_map[args.prompt]

    # Step 6 & 7: Evaluate (supports comma-separated --eval-csv and --output)
    sample_val = None if args.sample < 0 else args.sample
    sample_suffix = f"n{sample_val}" if sample_val else "full"
    eval_csvs = [p.strip() for p in args.eval_csv.split(",") if p.strip()]
    outputs = [p.strip() for p in args.output.split(",") if p.strip()] if args.output else []

    for i, csv_path in enumerate(eval_csvs):
        if i < len(outputs):
            output_name = outputs[i]
        else:
            stem = Path(csv_path).stem
            suffix = f"{stem}_{sample_suffix}" if len(eval_csvs) > 1 else sample_suffix
            output_name = f"{args.retriever}_{args.llm.replace('/', '_')}_{suffix}.csv"

        run_evaluation(
            retriever=retriever,
            llm=llm,
            emb_model=emb_model,
            csv_path=csv_path,
            sample_size=sample_val,
            output_filename=output_name,
            prompt_formatter=prompt_fn,
            top_k=args.k
        )

if __name__ == "__main__":
    main()

