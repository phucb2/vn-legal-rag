import os
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS

from .config import (
    DOCUMENTS_PATH,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_BATCH_SIZE,
    FAISS_DIR
)
from .embeddings import get_embedding_model

def load_text_documents(path: Path | str = DOCUMENTS_PATH, limit: Optional[int] = None) -> List[Document]:
    """Load text documents from folder, normalizing linebreaks and whitespace."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document directory does not exist: {path}")

    filenames = sorted([f for f in os.listdir(path) if f.endswith(".txt")])
    if limit is not None:
        filenames = filenames[:limit]

    documents = []
    for filename in tqdm(filenames, desc="Loading documents"):
        file_path = path / filename
        try:
            loader = TextLoader(str(file_path), encoding="utf-8")
            raw_docs = loader.load()
            for doc in raw_docs:
                content = doc.page_content.replace("\n", " ").strip()
                doc.page_content = content
                doc.metadata["source_file"] = filename
                documents.append(doc)
        except Exception as e:
            print(f"Skipping {filename} due to read error: {e}")
    return documents

def chunk_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> List[Document]:
    """Split documents into overlapping fixed-size chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    return chunks


def chunk_legal_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> List[Document]:
    """
    Structure-aware legal splitter: splits on Vietnamese statutory boundaries
    (Chương / Điều) first, then subdivides oversized articles with
    RecursiveCharacterTextSplitter.
    """
    import re
    article_pattern = re.compile(r'(?=(?:Chương\s+[IVXLC]+|Điều\s+\d+[\.:]))')
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    chunks: List[Document] = []
    for doc in documents:
        sections = [s.strip() for s in article_pattern.split(doc.page_content) if s.strip()]
        if not sections:
            sections = [doc.page_content]
        for sec in sections:
            sub_doc = Document(page_content=sec, metadata=dict(doc.metadata))
            if len(sec) <= chunk_size:
                chunks.append(sub_doc)
            else:
                chunks.extend(fallback_splitter.split_documents([sub_doc]))
    return chunks

def build_faiss_index(
    chunks: List[Document],
    embedding_model_name: str,
    output_dir: Path | str = FAISS_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: Optional[str] = None
) -> FAISS:
    """Build and save FAISS vector index from chunked documents."""
    output_dir = Path(output_dir)
    embeddings = get_embedding_model(embedding_model_name, device=device)

    vectorstore = None
    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]

    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding and adding to FAISS"):
        batch_texts = texts[i : i + batch_size]
        batch_meta = metadatas[i : i + batch_size]
        batch_embeddings = embeddings.embed_documents(batch_texts)

        if vectorstore is None:
            vectorstore = FAISS.from_embeddings(
                text_embeddings=list(zip(batch_texts, batch_embeddings)),
                embedding=embeddings,
                metadatas=batch_meta
            )
        else:
            vectorstore.add_embeddings(
                text_embeddings=list(zip(batch_texts, batch_embeddings)),
                metadatas=batch_meta
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(output_dir))
    print(f"FAISS vectorstore saved to '{output_dir}'.")
    return vectorstore

def load_faiss_index(
    index_dir: Path | str = FAISS_DIR,
    embedding_model_name: str = "keepitreal/vietnamese-sbert",
    device: Optional[str] = None
) -> FAISS:
    """Load existing FAISS index from disk."""
    try:
        import faiss
        faiss.omp_set_num_threads(1)
    except Exception:
        pass
    embeddings = get_embedding_model(embedding_model_name, device=device)
    vectorstore = FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore

