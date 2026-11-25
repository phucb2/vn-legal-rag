import os
from pathlib import Path
from typing import Optional, Dict, Any, List
import pandas as pd
from tqdm import tqdm
from rich.console import Console
from rich.table import Table

from .config import EVAL_CSV_PATH, RESULTS_DIR
from .metrics import compute_metrics
from .llm import format_baseline_prompt

console = Console()

def run_evaluation(
    retriever,
    llm,
    emb_model,
    csv_path: Path | str = EVAL_CSV_PATH,
    sample_size: Optional[int] = None,
    output_filename: str = "eval_results.csv",
    prompt_formatter = format_baseline_prompt,
    top_k: int = 5
) -> pd.DataFrame:
    """
    Run evaluation across QA dataset, computing Cosine Similarity, Jaccard,
    Token Overlap, BLEU, and ROUGE-L with periodic saving.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["Câu Hỏi", "Trả lời"]).reset_index(drop=True)

    if sample_size is not None and sample_size > 0:
        df = df.head(sample_size)
        console.print(f"[bold cyan]Running evaluation on a sample of {len(df)} questions...[/bold cyan]")
    else:
        console.print(f"[bold cyan]Running evaluation on all {len(df)} questions...[/bold cyan]")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / output_filename

    results: List[Dict[str, Any]] = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating RAG"):
        question = str(row["Câu Hỏi"]).strip()
        ground_truth = str(row["Trả lời"]).strip()

        retrieved_sources = ""
        try:
            # 1. Retrieve
            retrieved_docs = retriever.retrieve(question, k=top_k)
            retrieved_sources = "; ".join([str(doc.metadata.get("source_file", "")) for doc in retrieved_docs])
            context = "\n".join([doc.page_content for doc in retrieved_docs])

            # 2. Generate
            prompt = prompt_formatter(question, context)
            response = llm.invoke(prompt) if hasattr(llm, "invoke") else str(llm(prompt))
            response = str(response).strip()
        except Exception as e:
            console.print(f"[red]Error processing question {idx}: {e}[/red]")
            response = ""

        # 3. Score
        metrics = compute_metrics(response, ground_truth, emb_model=emb_model)
        record = {
            "index": idx,
            "question": question,
            "ground_truth": ground_truth,
            "prediction": response,
            "retrieved_sources": retrieved_sources,
            **metrics
        }
        results.append(record)

        # Periodic autosave every 25 rows
        if (idx + 1) % 25 == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(out_path, index=False)
    console.print(f"\n[bold green]Saved detailed evaluation results to {out_path}[/bold green]")

    # Print summary table
    metric_cols = ["Cosine_Similarity", "Jaccard_Similarity", "Token_Overlap", "BLEU_Score", "ROUGE_L"]
    valid_cols = [c for c in metric_cols if c in results_df.columns]
    mean_metrics = results_df[valid_cols].mean().to_dict()

    table = Table(title=f"Evaluation Summary: {output_filename}")
    table.add_column("Metric", justify="left", style="cyan", no_wrap=True)
    table.add_column("Mean Score", justify="right", style="green")

    for metric_name, val in mean_metrics.items():
        table.add_row(metric_name, f"{val:.4f}")

    console.print(table)
    return results_df

