"""Run document processing pipeline on any file."""

import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_pipeline(file_path, query="what is this about", top_k=3):
    """
    Run complete pipeline on a document.

    Args:
        file_path: Path to document file
        query: Search query
        top_k: Number of results to return
    """
    from src.chunking import chunk_documents
    from src.loaders import load_document
    from src.retrieval import retrieve

    print("\n" + "=" * 70)
    print(f"FILE: {file_path}")
    print("=" * 70)

    # Step 1: Load
    print("\n[1/3] Loading document...")
    try:
        documents = load_document(file_path)
        print(f"✓ Loaded {len(documents)} document(s)")
        print(f"  Content size: {len(documents[0].page_content)} chars")
    except Exception as e:
        print(f"✗ Error loading: {e}")
        return None

    # Step 2: Chunk
    print("\n[2/3] Chunking document...")
    try:
        chunks = chunk_documents(documents, chunk_size=1000, overlap=200)
        print(f"✓ Created {len(chunks)} chunks")
    except Exception as e:
        print(f"✗ Error chunking: {e}")
        return None

    # Step 3: Retrieve
    print(f"\n[3/3] Retrieving (Query: '{query}')...")
    try:
        results = retrieve(query, chunks, top_k=top_k)
        print(f"✓ Retrieved {len(results)} results")

        print("\n" + "-" * 70)
        for i, result in enumerate(results, 1):
            print(f"\nResult {i}:")
            print(f"Content: {result.page_content[:200]}...")
            print(f"Metadata: {result.metadata}")

    except Exception as e:
        print(f"✗ Error retrieving: {e}")
        import traceback

        traceback.print_exc()
        return None

    print("\n" + "=" * 70)
    print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)

    return results


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("INTERACTIVE DOCUMENT PROCESSING PIPELINE")
    print("=" * 70)

    # Get file path from user
    while True:
        file_path = input(
            "\nEnter the file path to process (or 'quit' to exit): "
        ).strip()

        if file_path.lower() == "quit":
            print("Exiting pipeline.")
            sys.exit(0)

        if not file_path:
            print("✗ File path cannot be empty. Please try again.")
            continue

        if not Path(file_path).exists():
            print(f"✗ File not found: {file_path}")
            print("Please provide a valid file path.")
            continue

        break

    # Get query from user
    while True:
        query = input(
            "\nEnter your search query "
            "(or press Enter for default 'what is this about'): "
        ).strip()

        if not query:
            query = "what is this about"

        break

    # Get top_k from user
    while True:
        try:
            top_k_input = input(
                "\nEnter number of results to retrieve (default: 3): "
            ).strip()
            if not top_k_input:
                top_k = 3
            else:
                top_k = int(top_k_input)
                if top_k < 1:
                    print("✗ Please enter a number greater than 0.")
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

    # Display results in detail
    if results:
        print("\n" + "=" * 70)
        print("RETRIEVED CHUNKS DETAILS")
        print("=" * 70)

        for i, result in enumerate(results, 1):
            print(f"\n{'─' * 70}")
            print(f"CHUNK {i}")
            print(f"{'─' * 70}")
            print(f"\nContent:\n{result.page_content}")
            print(f"\nMetadata: {result.metadata}")

    print("\n" + "=" * 70)
    print("Pipeline execution completed!")
    print("=" * 70)
