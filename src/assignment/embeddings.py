import torch
from typing import Optional
from .config import DEFAULT_EMBEDDING_MODEL, get_device

def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL, device: Optional[str] = None):
    """
    Instantiate HuggingFace embeddings on the target device (mps, cuda, or cpu).
    """
    if device is None:
        device = get_device()
    
    # Use langchain_huggingface (recommended) or fallback
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    model_kwargs = {"device": device}
    encode_kwargs = {}
    query_encode_kwargs = {}

    if "qwen" in model_name.lower():
        model_kwargs["trust_remote_code"] = True
        if device == "cuda":
            model_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        encode_kwargs = {"batch_size": 64, "normalize_embeddings": True}
        query_encode_kwargs = {"normalize_embeddings": True}
        if "qwen3-embedding" in model_name.lower():
            query_encode_kwargs["prompt_name"] = "query"

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
        query_encode_kwargs=query_encode_kwargs,
    )

