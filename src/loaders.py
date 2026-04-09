"""PDF document loaders."""

import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_core.documents import Document

from src.utils import load_config

logger = logging.getLogger(__name__)
config = load_config()


def load_unstructured(file_path: str) -> List[Document]:
    """
    Load PDF using UnstructuredFileLoader.

    Args:
        file_path: Path to the PDF file

    Returns:
        List of Document objects
    """
    try:
        loader = UnstructuredFileLoader(file_path)
        docs = loader.load()
        logger.info(f"Loaded PDF using Unstructured: {file_path}")
        return docs
    except ImportError:
        raise RuntimeError("pip install unstructured")


def load_pdf(file_path: str) -> List[Document]:
    """Load PDF using loader specified in config."""
    pdf_config = config["loaders"]["pdf"]
    loader_type = pdf_config["type"]

    try:
        if loader_type == "pymupdf4llm":
            import pymupdf4llm

            text = pymupdf4llm.to_markdown(file_path)
            logger.info(f"Loaded PDF using pymupdf4llm: {file_path}")
        elif loader_type == "unstructured":
            docs = load_unstructured(file_path)
            return docs
        else:
            raise ValueError(f"Unsupported PDF loader type: {loader_type}")
    except ImportError:
        raise RuntimeError(f"pip install {loader_type}")

    return [
        Document(
            page_content=text,
            metadata={
                "source": file_path,
                "type": "pdf",
                "loader": loader_type,
            },
        )
    ]


def load_document(file_path: str) -> List[Document]:
    """Load PDF document."""
    ext = Path(file_path).suffix.lower()

    if ext != ".pdf":
        logger.error(
            f"Unsupported format: {ext}. Only PDF files are supported."
        )
        raise ValueError(
            f"Unsupported format: {ext}. Only PDF files are supported."
        )

    return load_pdf(file_path)
