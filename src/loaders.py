"""Document loaders for multiple file types using LangChain."""

import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    CSVLoader,
    TextLoader,
    UnstructuredFileLoader,
)
from langchain_core.documents import Document

from src.utils import load_config

logger = logging.getLogger(__name__)
config = load_config()

SUPPORTED_FORMATS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".csv": "csv",
    ".html": "html",
}


def load_pdf(file_path: str) -> List[Document]:
    """Load PDF file."""
    try:
        pdf_config = config["loaders"]["pdf"]
        loader_type = pdf_config.get("type", "pymupdf4llm")

        if loader_type == "pymupdf4llm":
            import pymupdf4llm

            text = pymupdf4llm.to_markdown(file_path)
            logger.info(f"Loaded PDF using pymupdf4llm: {file_path}")
            return [
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path,
                        "type": "pdf",
                        "loader": "pymupdf4llm",
                    },
                )
            ]
        elif loader_type == "pymupdf":
            import fitz

            doc = fitz.open(file_path)
            text = "".join(page.get_text() for page in doc)
            doc.close()
            logger.info(f"Loaded PDF using pymupdf: {file_path}")
            return [
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path,
                        "type": "pdf",
                        "loader": "pymupdf",
                    },
                )
            ]
        else:
            raise ValueError(f"Unsupported PDF loader: {loader_type}")
    except ImportError as e:
        raise RuntimeError(f"Missing dependency: {e}") from e


def load_text(file_path: str) -> List[Document]:
    """Load text file using LangChain TextLoader."""
    try:
        loader = TextLoader(file_path)
        docs = loader.load()
        logger.info(f"Loaded TXT file: {file_path}")
        return docs
    except Exception as e:
        logger.error(f"Error loading TXT: {e}")
        raise


def load_csv(file_path: str) -> List[Document]:
    """Load CSV file using LangChain CSVLoader."""
    try:
        loader = CSVLoader(file_path, csv_encoding="utf-8")
        docs = loader.load()
        logger.info(f"Loaded CSV file: {file_path}")
        return docs
    except Exception as e:
        logger.error(f"Error loading CSV: {e}")
        raise


def load_html(file_path: str) -> List[Document]:
    """Load HTML file using UnstructuredFileLoader."""
    try:
        loader = UnstructuredFileLoader(file_path)
        docs = loader.load()
        logger.info(f"Loaded HTML file: {file_path}")
        return docs
    except ImportError as e:
        raise RuntimeError("pip install unstructured[html]") from e
    except Exception as e:
        logger.error(f"Error loading HTML: {e}")
        raise


def load_docx(file_path: str) -> List[Document]:
    """Load DOCX file using UnstructuredFileLoader."""
    try:
        loader = UnstructuredFileLoader(file_path)
        docs = loader.load()
        logger.info(f"Loaded DOCX file: {file_path}")
        return docs
    except ImportError as e:
        raise RuntimeError("pip install unstructured[docx]") from e
    except Exception as e:
        logger.error(f"Error loading DOCX: {e}")
        raise


def load_document(file_path: str) -> List[Document]:
    """Load document based on file type.

    Supports: PDF, DOCX, TXT, CSV, HTML

    Args:
        file_path: Path to document file

    Returns:
        List of Document objects

    Raises:
        ValueError: If file format not supported
    """
    ext = Path(file_path).suffix.lower()

    if ext not in SUPPORTED_FORMATS:
        supported = ", ".join(SUPPORTED_FORMATS.keys())
        error_msg = (
            f"Unsupported format: {ext}. " f"Supported formats: {supported}"
        )
        logger.error(error_msg)
        raise ValueError(error_msg)

    file_type = SUPPORTED_FORMATS[ext]

    loaders = {
        "pdf": load_pdf,
        "docx": load_docx,
        "txt": load_text,
        "csv": load_csv,
        "html": load_html,
    }

    return loaders[file_type](file_path)
