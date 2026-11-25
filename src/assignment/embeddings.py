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

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device}
    )

