"""Simple document loaders for multiple formats."""

import logging
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredFileLoader,
    UnstructuredHTMLLoader,
)

from src.utils import load_config

logger = logging.getLogger(__name__)
config = load_config()


def load_unstructured(
    file_path: str, file_type: Optional[str] = None
) -> List[Document]:
    """
    Load document using UnstructuredFileLoader.

    Args:
        file_path: Path to the file
        file_type: Type of file (pdf, txt, csv, html, docx)

    Returns:
        List of Document objects
    """
    try:
        if file_type == "html":
            loader = UnstructuredHTMLLoader(file_path)
        elif file_type == "docx":
            loader = UnstructuredWordDocumentLoader(file_path)
        else:
            loader = UnstructuredFileLoader(file_path)

        docs = loader.load()
        logger.info(f"Loaded {file_type} using Unstructured: {file_path}")
        return docs
    except ImportError:
        raise RuntimeError("pip install unstructured")


def load_pdf(file_path: str) -> List[Document]:
    """Loading PDF using loader specified in config."""
    pdf_config = config["loaders"]["pdf"]
    loader_type = pdf_config["type"]

    try:
        if loader_type == "pymupdf4llm":
            import pymupdf4llm

            text = pymupdf4llm.to_markdown(file_path)
            logger.info(f"Loaded PDF using pymupdf4llm: {file_path}")
        elif loader_type == "pymupdf":
            import fitz  # PyMuPDF

            doc = fitz.open(file_path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            logger.info(f"Loaded PDF using pymupdf: {file_path}")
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


def load_txt(file_path: str) -> List[Document]:
    """Load TXT file using loader specified in config."""
    txt_config = config["loaders"]["txt"]
    loader_type = txt_config["type"]

    try:
        if loader_type == "textloader":
            loader = TextLoader(
                file_path, encoding=txt_config["parameters"]["encoding"]
            )
            docs = loader.load()
            logger.info(f"Loaded TXT using TextLoader: {file_path}")
        elif loader_type == "unstructured":
            docs = load_unstructured(file_path, "txt")
        else:
            raise ValueError(f"Unsupported TXT loader: {loader_type}")
    except ImportError:
        raise RuntimeError("pip install langchain-community")

    for doc in docs:
        doc.metadata["type"] = "txt"
        doc.metadata["loader"] = loader_type
    return docs


def load_csv(file_path: str) -> List[Document]:
    """Load CSV file using loader specified in config."""
    csv_config = config["loaders"]["csv"]
    loader_type = csv_config["type"]

    try:
        if loader_type == "csvloader":
            loader = CSVLoader(
                file_path, encoding=csv_config["parameters"]["encoding"]
            )
            docs = loader.load()
            logger.info(f"Loaded CSV using CSVLoader: {file_path}")
        elif loader_type == "unstructured":
            docs = load_unstructured(file_path, "csv")
        else:
            raise ValueError(f"Unsupported CSV loader: {loader_type}")
    except ImportError:
        raise RuntimeError("pip install langchain-community")

    for doc in docs:
        doc.metadata["type"] = "csv"
        doc.metadata["loader"] = loader_type
    return docs


def load_html(file_path: str) -> List[Document]:
    """Load HTML file using loader specified in config."""
    html_config = config["loaders"]["html"]
    loader_type = html_config["type"]

    try:
        if loader_type == "beautifulsoup":
            loader = BSHTMLLoader(file_path)
            docs = loader.load()
            logger.info(f"Loaded HTML using BeautifulSoup: {file_path}")
        elif loader_type == "unstructured":
            docs = load_unstructured(file_path, "html")
        else:
            raise ValueError(f"Unsupported HTML loader: {loader_type}")
    except ImportError:
        raise RuntimeError("pip install langchain-community")

    for doc in docs:
        doc.metadata["type"] = "html"
        doc.metadata["loader"] = loader_type
    return docs


def load_docx(file_path: str) -> List[Document]:
    """Load DOCX file using loader specified in config."""
    doc_config = config["loaders"]["doc"]
    loader_type = doc_config["type"]

    try:
        if loader_type == "unstructured":
            docs = load_unstructured(file_path, "docx")
        elif loader_type == "docx":
            from langchain_community.document_loaders import Docx2txtLoader

            loader = Docx2txtLoader(file_path)
            docs = loader.load()
            logger.info(f"Loaded DOCX using Docx2txt: {file_path}")
        else:
            raise ValueError(f"Unsupported DOCX loader: {loader_type}")
    except ImportError:
        raise RuntimeError("pip install langchain-community")

    for doc in docs:
        doc.metadata["type"] = "docx"
        doc.metadata["loader"] = loader_type
    return docs


def load_document(file_path: str) -> List[Document]:
    """Auto-detect file type and load."""
    ext = Path(file_path).suffix.lower()

    loaders = {
        ".pdf": load_pdf,
        ".txt": load_txt,
        ".csv": load_csv,
        ".html": load_html,
        ".htm": load_html,
        ".docx": load_docx,
        ".doc": load_docx,
    }

    if ext not in loaders:
        logger.error(f"Unsupported format: {ext}")
        raise ValueError(f"Unsupported format: {ext}")

    return loaders[ext](file_path)
