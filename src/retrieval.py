"""Retrieval using LangChain embeddings and cosine similarity."""

import logging
from typing import List

import numpy as np
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def retrieve(
    query: str,
    documents: List[Document],
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 5,
) -> List[Document]:
    """
    Retrieve most relevant documents for a query using embeddings
    and cosine similarity.

    Args:
        query: Search query
        documents: List of Document objects
        embedding_model: HuggingFace embedding model name
        top_k: Number of results to return

    Returns:
        Top-k most relevant Document objects
    """
    # Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    logger.info(f"Loaded embedding model: {embedding_model}")

    # Embed query
    query_embedding = embeddings.embed_query(query)
    logger.info(f"Query embedded: {len(query_embedding)} dimensions")

    # Embed documents
    doc_texts = [doc.page_content for doc in documents]
    doc_embeddings = embeddings.embed_documents(doc_texts)
    logger.info(f"Embedded {len(documents)} documents")

    # Calculate cosine similarity
    query_embedding = np.array(query_embedding).reshape(1, -1)
    doc_embeddings = np.array(doc_embeddings)
    similarities = cosine_similarity(query_embedding, doc_embeddings)[0]

    # Get top-k results
    top_indices = np.argsort(similarities)[::-1][:top_k]
    results = [documents[i] for i in top_indices]

    logger.info(f"Retrieved {len(results)} results for query: {query[:50]}")

    return results
