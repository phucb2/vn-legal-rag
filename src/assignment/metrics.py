import re
import numpy as np
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from typing import Optional, Dict

def normalize_text(text: str) -> str:
    """Normalize Vietnamese text for evaluation: lowercase, remove punctuation and extra spaces."""
    text = str(text).lower().replace("\n", " ").strip()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def cosine_similarity_score(pred: str, true: str, emb_model) -> float:
    """Calculate cosine similarity between embedding vectors of prediction and ground truth."""
    if not pred or not true:
        return 0.0
    pred_vec = emb_model.embed_query(pred)
    true_vec = emb_model.embed_query(true)
    return float(cosine_similarity([pred_vec], [true_vec])[0][0])

def jaccard_similarity(pred: str, true: str) -> float:
    """Calculate word-level Jaccard similarity between prediction and ground truth."""
    pred_words = set(normalize_text(pred).split())
    true_words = set(normalize_text(true).split())
    if not pred_words or not true_words:
        return 0.0
    return len(pred_words & true_words) / len(pred_words | true_words)

def token_overlap_score(pred: str, true: str) -> float:
    """Fraction of reference tokens present in the generated answer."""
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not true_words:
        return 0.0
    return sum((Counter(pred_words) & Counter(true_words)).values()) / len(true_words)

def bleu_score_simple(pred: str, true: str) -> float:
    """Simple unigram BLEU score with brevity penalty."""
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    overlap = sum((Counter(pred_words) & Counter(true_words)).values())
    precision = overlap / len(pred_words)
    bp = 1.0 if len(pred_words) >= len(true_words) else np.exp(1 - len(true_words)/len(pred_words))
    return float(bp * precision)

def rouge_l_score(pred: str, true: str) -> float:
    """ROUGE-L based on Longest Common Subsequence (LCS)."""
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    m, n = len(pred_words), len(true_words)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(1, m+1):
        for j in range(1, n+1):
            if pred_words[i-1] == true_words[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    precision = lcs / m
    recall = lcs / n
    return float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

def semantic_containment(pred: str, true: str) -> float:
    """Checks if reference content is strictly contained in prediction."""
    pred_norm = normalize_text(pred)
    true_norm = normalize_text(true)
    if not true_norm:
        return 0.0
    if true_norm in pred_norm:
        return 1.0
    pred_words = set(pred_norm.split())
    true_words = set(true_norm.split())
    return 1.0 if true_words.issubset(pred_words) else 0.0

def compute_metrics(pred: str, true: str, emb_model=None) -> Dict[str, float]:
    """Compute all evaluation metrics defined in the assignment."""
    metrics = {
        "Jaccard_Similarity": jaccard_similarity(pred, true),
        "Token_Overlap": token_overlap_score(pred, true),
        "BLEU_Score": bleu_score_simple(pred, true),
        "ROUGE_L": rouge_l_score(pred, true),
        "Containment": semantic_containment(pred, true)
    }
    if emb_model is not None:
        metrics["Cosine_Similarity"] = cosine_similarity_score(pred, true, emb_model)
    return metrics

