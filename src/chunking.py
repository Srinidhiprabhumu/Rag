"""Document chunking using LangChain."""

import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def chunk_text(
    text: str, chunk_size: int = 1000, overlap: int = 200
) -> List[str]:
    """
    Split text into chunks using LangChain.

    Args:
        text: Text to split
        chunk_size: Size of each chunk
        overlap: Overlap between chunks

    Returns:
        List of text chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_text(text)


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> List[Document]:
    """
    Split documents into chunks using LangChain.

    Args:
        documents: List of Document objects
        chunk_size: Size of each chunk
        overlap: Overlap between chunks

    Returns:
        List of Document chunks with metadata
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []
    for doc in documents:
        text_chunks = splitter.split_text(doc.page_content)
        for i, chunk_content in enumerate(text_chunks):
            chunk_meta = {**doc.metadata, "chunk_index": i}
            chunks.append(
                Document(
                    page_content=chunk_content,
                    metadata=chunk_meta,
                )
            )
        logger.info(
            f"Chunked {doc.metadata.get('source', 'unknown')}: "
            f"{len(text_chunks)} chunks"
        )

    logger.info(
        f"Created {len(chunks)} chunks from {len(documents)} documents"
    )
    return chunks
