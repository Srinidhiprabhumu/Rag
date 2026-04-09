"""Run document processing pipeline on any file."""

import logging
import sys
from pathlib import Path

from src.loaders import SUPPORTED_FORMATS

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def validate_file(file_path: str) -> bool:
    """Validate file exists and is supported.

    Args:
        file_path: Path to check

    Returns:
        True if file is valid

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format not supported
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        supported = ", ".join(SUPPORTED_FORMATS.keys())
        raise ValueError(
            f"Unsupported format: {ext}. " f"Supported: {supported}"
        )

    return True


def get_chunking_params(file_type: str) -> dict:
    """Get optimal chunking parameters by file type.

    Args:
        file_type: Type of file (pdf, txt, csv, etc)

    Returns:
        Dictionary with chunk_size and overlap
    """
    defaults = {
        "pdf": {"chunk_size": 1000, "overlap": 200},
        "txt": {"chunk_size": 1000, "overlap": 200},
        "csv": {"chunk_size": 500, "overlap": 50},
        "docx": {"chunk_size": 1000, "overlap": 200},
        "html": {"chunk_size": 800, "overlap": 150},
    }
    return defaults.get(file_type, {"chunk_size": 1000, "overlap": 200})


def run_pipeline(file_path, query="what is this about", top_k=3):
    """Run complete pipeline on any document type dynamically.

    Args:
        file_path: Path to document file
        query: Search query
        top_k: Number of results to return

    Returns:
        List of Document objects or None on error
    """
    from src.chunking import chunk_documents
    from src.loaders import SUPPORTED_FORMATS, load_document
    from src.retrieval import retrieve

    print("\n" + "=" * 70)
    print(f"FILE: {file_path}")
    print("=" * 70)

    # Get file type
    ext = Path(file_path).suffix.lower()
    file_type = SUPPORTED_FORMATS.get(ext, "unknown")
    print(f"[*] File type: {file_type.upper()}")

    # Step 1: Load document
    print("\n[1/3] Loading document...")
    try:
        documents = load_document(file_path)
        print(f"✓ Loaded {len(documents)} document(s)")
        total_chars = sum(len(doc.page_content) for doc in documents)
        print(f"  Total content size: {total_chars:,} chars")
    except Exception as e:
        print(f"✗ Error loading: {e}")
        logger.error(f"Load error for {file_path}: {e}", exc_info=True)
        return None

    # Step 2: Chunk documents
    print("\n[2/3] Chunking document...")
    try:
        chunking_params = get_chunking_params(file_type)
        chunks = chunk_documents(
            documents,
            chunk_size=chunking_params["chunk_size"],
            overlap=chunking_params["overlap"],
        )
        print(f"✓ Created {len(chunks)} chunks")
        print(
            f"  (chunk_size={chunking_params['chunk_size']}, "
            f"overlap={chunking_params['overlap']})"
        )
    except Exception as e:
        print(f"✗ Error chunking: {e}")
        logger.error(f"Chunking error: {e}", exc_info=True)
        return None

    # Step 3: Retrieve relevant chunks
    print(f"\n[3/3] Retrieving (Query: '{query}')...")
    try:
        results = retrieve(query, chunks, top_k=top_k)
        print(f"✓ Retrieved {len(results)} results")

        print("\n" + "-" * 70)
        for i, result in enumerate(results, 1):
            preview = result.page_content[:150].replace("\n", " ")
            print(f"\nResult {i}:")
            print(f"  Preview: {preview}...")
            print(f"  Metadata: {result.metadata}")

    except Exception as e:
        print(f"✗ Error retrieving: {e}")
        logger.error(f"Retrieval error: {e}", exc_info=True)
        return None

    print("\n" + "=" * 70)
    print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)

    return results


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("INTERACTIVE DOCUMENT PROCESSING PIPELINE")
    print("=" * 70)
    supported = ", ".join(SUPPORTED_FORMATS.keys())
    print(f"Supported formats: {supported}")

    # Get file path from user
    while True:
        file_path = input(
            "\nEnter file path to process (or 'quit' to exit): "
        ).strip()

        if file_path.lower() == "quit":
            print("Exiting pipeline.")
            sys.exit(0)

        if not file_path:
            print("✗ File path cannot be empty.")
            continue

        try:
            validate_file(file_path)
            break
        except (FileNotFoundError, ValueError) as e:
            print(f"✗ {e}")
            continue

    # Get query from user
    while True:
        query = input(
            "\nEnter search query " "(or press Enter for default): "
        ).strip()

        if not query:
            query = "what is this about"

        break

    # Get top_k from user
    while True:
        try:
            top_k_input = input(
                "\nNumber of results to retrieve (default 3): "
            ).strip()
            if not top_k_input:
                top_k = 3
            else:
                top_k = int(top_k_input)
                if top_k < 1:
                    print("✗ Please enter a number > 0.")
                    continue
            break
        except ValueError:
            print("✗ Please enter a valid number.")
            continue

    # Run pipeline
    print("\n" + "=" * 70)
    print("Running pipeline...")
    print("=" * 70)

    results = run_pipeline(file_path, query, top_k)

    # Display detailed results
    if results:
        print("\n" + "=" * 70)
        print("RETRIEVED CHUNKS DETAILS")
        print("=" * 70)

        for i, result in enumerate(results, 1):
            print(f"\n{'─' * 70}")
            print(f"CHUNK {i}")
            print(f"{'─' * 70}")
            print(f"Content:\n{result.page_content}")
            print(f"\nMetadata: {result.metadata}")

    print("\n" + "=" * 70)
    print("Pipeline execution completed!")
    print("=" * 70)
