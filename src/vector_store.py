"""ChromaDB."""

import chromadb
from langchain_core.documents import Document

class VectorStore:
    def __init__(self):
        self.coll = chromadb.EphemeralClient().get_or_create_collection("docs")

    def add(self, docs: list, embs: list):
        self.coll.add(ids=[f"doc_{i}" for i in range(len(docs))], embeddings=embs, documents=[d.page_content for d in docs], metadatas=[d.metadata for d in docs])

    def query(self, query_emb: list, k: int = 5) -> list:
        r = self.coll.query(query_embeddings=[query_emb], n_results=k)
        return [Document(page_content=r["documents"][0][i], metadata=r["metadatas"][0][i]) for i in range(len(r["documents"][0]))]
