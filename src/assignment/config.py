import os
from pathlib import Path
import torch

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_PATH = DATA_DIR / "export_1"
DATASET_ZIP = DATA_DIR / "Dataset.zip"
EVAL_CSV_PATH = DATA_DIR / "res.csv"
RESULTS_DIR = BASE_DIR / "results"
FAISS_DIR = BASE_DIR / "faiss_db"

# Google Sheet fallback URL
GOOGLE_SHEET_ID = "1g1qkvooaqaGk0rqgGTQw2YPltc_CZd1km-g33_vxMCE"
GOOGLE_SHEET_CSV_URL = f"https://docs.google.com/spreadsheets/d/{GOOGLE_SHEET_ID}/export?format=csv"

# Models & Indexing Defaults
DEFAULT_EMBEDDING_MODEL = "keepitreal/vietnamese-sbert"
DEFAULT_LLM_MODEL = "Qwen/Qwen1.5-1.8B"
# 500 chars keeps Vietnamese legal chunks within vietnamese-sbert's 256-token max_seq_length
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 5
DEFAULT_BATCH_SIZE = 512
DEFAULT_RERANKER_BATCH_SIZE = 16
DEFAULT_RERANKER_MAX_LENGTH = 512

def get_device() -> str:
    """Auto-detect optimal compute device (CUDA -> Apple Silicon MPS -> CPU)."""
    override = os.getenv("DEVICE")
    if override:
        return override
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

