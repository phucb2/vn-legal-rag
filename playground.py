# Human playground, AI not touch this

from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from pathlib import Path


root = Path('data/export_1')
DOC_ID = '5673_QĐ-UBND.txt'
doc_path = root / DOC_ID

with open(doc_path, 'r', encoding='utf-8') as f:
    content = f.read()
    print(content[:100])

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap=20,
    add_start_index=True, # good for retriever
    separators=["\n\n", "\n", ".", " "],
)
from langchain_core.documents import Document
docs = [Document(page_content=content, metadata={})]

chunks = splitter.split_documents(docs)

print(chunks[0].metadata, chunks[0].page_content)
print("="*50)
print(chunks[-1].metadata, chunks[-1].page_content)