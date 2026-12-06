from typing import List, Dict, Any, Optional, Tuple
import torch
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from .config import DEFAULT_RERANKER_BATCH_SIZE, DEFAULT_RERANKER_MAX_LENGTH, get_device

class DenseRetriever:
    """Standard vector similarity search via FAISS."""
    def __init__(self, vectorstore: FAISS, k: int = 5):
        self.vectorstore = vectorstore
        self.k = k

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        top_k = k if k is not None else self.k
        return self.vectorstore.similarity_search(query, k=top_k)

class BM25Retriever:
    """Lexical keyword matching via BM25, crucial for exact statute and decree references."""
    def __init__(self, documents: List[Document], k: int = 5):
        self.documents = documents
        self.k = k
        # Simple whitespace + lowercase tokenization for Vietnamese
        tokenized_corpus = [doc.page_content.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        top_k = k if k is not None else self.k
        tokenized_query = query.lower().split()
        top_docs = self.bm25.get_top_n(tokenized_query, self.documents, n=top_k)
        return top_docs

class HybridRetriever:
    """
    Hybrid Retriever combining Dense (FAISS) and Lexical (BM25)
    using Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, dense_retriever: DenseRetriever, bm25_retriever: BM25Retriever, k: int = 5, rrf_k: int = 60):
        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.k = k
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        top_k = k if k is not None else self.k
        
        # Retrieve candidates from both systems
        dense_results = self.dense.retrieve(query, k=top_k * 2)
        bm25_results = self.bm25.retrieve(query, k=top_k * 2)

        # Reciprocal Rank Fusion (RRF)
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for rank, doc in enumerate(dense_results):
            content_key = doc.page_content[:200]
            doc_map[content_key] = doc
            scores[content_key] = scores.get(content_key, 0.0) + (1.0 / (self.rrf_k + rank + 1))

        for rank, doc in enumerate(bm25_results):
            content_key = doc.page_content[:200]
            doc_map[content_key] = doc
            scores[content_key] = scores.get(content_key, 0.0) + (1.0 / (self.rrf_k + rank + 1))

        # Sort by fused score
        ranked_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return [doc_map[key] for key in ranked_keys[:top_k]]


class _CrossEncoderScorer:
    """Pairwise relevance scorer backed by sentence_transformers.CrossEncoder."""

    def __init__(
        self,
        model_name: str,
        device: str,
        batch_size: int = DEFAULT_RERANKER_BATCH_SIZE,
        max_length: Optional[int] = None,
        trust_remote_code: bool = True,
    ):
        from sentence_transformers import CrossEncoder

        self.batch_size = batch_size
        model_kwargs = {"torch_dtype": torch.float16} if device in ("cuda", "mps") else {}
        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
            trust_remote_code=trust_remote_code,
            model_kwargs=model_kwargs,
        )

    def score(self, pairs: List[Tuple[str, str]]) -> List[float]:
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]


class _Qwen3RerankerScorer:
    """CausalLM yes/no logit reranker for Qwen3-Reranker models."""

    DEFAULT_INSTRUCTION = (
        "Given a legal query, retrieve relevant Vietnamese legal passages that answer the query"
    )
    SYSTEM_PROMPT = (
        'Judge whether the Document meets the requirements based on the Query and the '
        'Instruct provided. Note that the answer can only be "yes" or "no".'
    )

    def __init__(
        self,
        model_name: str,
        device: str,
        batch_size: int = DEFAULT_RERANKER_BATCH_SIZE,
        max_length: Optional[int] = None,
        trust_remote_code: bool = True,
        instruction: Optional[str] = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length or DEFAULT_RERANKER_MAX_LENGTH
        self.instruction = instruction or self.DEFAULT_INSTRUCTION

        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        ).eval()
        if device in ("cuda", "mps"):
            self.model = self.model.to(device)

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.prefix = f"<|im_start|>system\n{self.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def _format_pair(self, query: str, doc: str) -> str:
        return (
            f"{self.prefix}"
            f"<Instruct>: {self.instruction}\n"
            f"<Query>: {query}\n"
            f"<Document>: {doc}"
            f"{self.suffix}"
        )

    def score(self, pairs: List[Tuple[str, str]]) -> List[float]:
        prompts = [self._format_pair(q, d) for q, d in pairs]
        all_scores: List[float] = []
        with torch.inference_mode():
            for i in range(0, len(prompts), self.batch_size):
                batch_prompts = prompts[i : i + self.batch_size]
                inputs = self.tokenizer(
                    batch_prompts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = self.model(**inputs).logits[:, -1, :]
                yes_no = torch.stack(
                    [logits[:, self.token_false_id], logits[:, self.token_true_id]],
                    dim=1,
                )
                probs = torch.nn.functional.log_softmax(yes_no, dim=1)[:, 1].exp()
                all_scores.extend(float(s) for s in probs.tolist())
        return all_scores


def _resolve_reranker_backend(model_name: str, backend: str) -> str:
    if backend != "auto":
        return backend
    return "qwen3" if "qwen3-reranker" in model_name.lower() else "cross-encoder"


class RerankingRetriever:
    """
    Wraps a base retriever (Dense, BM25, or Hybrid), deduplicates candidates,
    and reranks them with a CrossEncoder or Qwen3-Reranker model before optional score filtering.
    """
    def __init__(
        self,
        base_retriever,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        k: int = 5,
        fetch_k: int = 20,
        min_score: Optional[float] = None,
        device: Optional[str] = None,
        batch_size: int = DEFAULT_RERANKER_BATCH_SIZE,
        max_length: Optional[int] = None,
        backend: str = "auto",
        trust_remote_code: bool = True,
        instruction: Optional[str] = None,
        scorer: Optional[Any] = None,
    ):
        self.base_retriever = base_retriever
        self.k = k
        self.fetch_k = fetch_k
        self.min_score = min_score
        resolved_device = device or get_device()

        if scorer is not None:
            self.scorer = scorer
        else:
            resolved_backend = _resolve_reranker_backend(model_name, backend)
            if resolved_backend == "qwen3":
                self.scorer = _Qwen3RerankerScorer(
                    model_name=model_name,
                    device=resolved_device,
                    batch_size=batch_size,
                    max_length=max_length,
                    trust_remote_code=trust_remote_code,
                    instruction=instruction,
                )
            elif resolved_backend == "cross-encoder":
                self.scorer = _CrossEncoderScorer(
                    model_name=model_name,
                    device=resolved_device,
                    batch_size=batch_size,
                    max_length=max_length,
                    trust_remote_code=trust_remote_code,
                )
            else:
                raise ValueError(f"Unsupported reranker backend: {resolved_backend}")

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        top_k = k if k is not None else self.k
        candidates = self.base_retriever.retrieve(query, k=max(self.fetch_k, top_k * 3))

        # Deduplicate by content prefix
        seen = set()
        unique_docs: List[Document] = []
        for doc in candidates:
            key = doc.page_content[:200]
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)

        if not unique_docs:
            return []

        pairs = [(query, doc.page_content) for doc in unique_docs]
        scores = self.scorer.score(pairs)
        scored = sorted(zip(scores, unique_docs), key=lambda x: float(x[0]), reverse=True)

        if self.min_score is not None:
            filtered = [doc for score, doc in scored if float(score) >= self.min_score]
            if filtered:
                return filtered[:top_k]

        return [doc for _, doc in scored[:top_k]]

