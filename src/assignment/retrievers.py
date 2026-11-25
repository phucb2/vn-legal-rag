from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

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


class RerankingRetriever:
    """
    Wraps a base retriever (Dense, BM25, or Hybrid), deduplicates candidates,
    and reranks them with a CrossEncoder model before optional score filtering.
    """
    def __init__(
        self,
        base_retriever,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        k: int = 5,
        fetch_k: int = 20,
        min_score: Optional[float] = None,
        device: Optional[str] = None
    ):
        from sentence_transformers import CrossEncoder
        self.base_retriever = base_retriever
        self.k = k
        self.fetch_k = fetch_k
        self.min_score = min_score
        self.cross_encoder = CrossEncoder(model_name, device=device)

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
        scores = self.cross_encoder.predict(pairs)
        scored = sorted(zip(scores, unique_docs), key=lambda x: float(x[0]), reverse=True)

        if self.min_score is not None:
            filtered = [doc for score, doc in scored if float(score) >= self.min_score]
            if filtered:
                return filtered[:top_k]

        return [doc for _, doc in scored[:top_k]]

