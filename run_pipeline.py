"""Run RAG pipeline."""

import logging
from pathlib import Path
from dotenv import load_dotenv
from src.workflow import RAG
from src.loaders import SUPPORTED_FORMATS

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run(file_path, query="what is this about", top_k=5):
    print("\n" + "="*70)
    print(f"FILE: {file_path}")
    print("="*70)
    
    try:
        rag = RAG()
        print("[OK] RAG initialized")
        
        print("\n[1/2] Ingesting...")
        result = rag.ingest(file_path)
        print(f"[OK] {result}")
        
        print(f"\n[2/2] Querying: '{query}'...")
        result = rag.query(query, top_k)
        print(f"[OK] Retrieved {result['docs']} docs")
        print("\n" + "-"*70)
        print("RESPONSE:")
        print("-"*70)
        print(result["response"])
        
        return result
    except Exception as e:
        print(f"[ERROR] {e}")
        logger.error(f"Error: {e}", exc_info=True)
        return None

if __name__ == "__main__":
    print("\n" + "="*70)
    print("RAG PIPELINE")
    print("="*70)
    
    supported = ", ".join(SUPPORTED_FORMATS.keys())
    print(f"\nSupported formats: {supported}")
    
    while True:
        file_path = input("\nEnter file path (or 'exit' to quit): ").strip()
        if file_path.lower() == 'exit':
            print("Exiting...")
            break
        
        if not Path(file_path).exists():
            print(f"[ERROR] File not found: {file_path}")
            continue
        
        query = input("Enter your query: ").strip()
        if not query:
            query = "what is this about"
        
        top_k_input = input("Top K results (default 5): ").strip()
        top_k = int(top_k_input) if top_k_input.isdigit() else 5
        
        print(f"\nRunning with:")
        print(f"  File: {file_path}")
        print(f"  Query: {query}")
        print(f"  Top K: {top_k}")
        
        result = run(file_path, query, top_k)
        
        if result:
            print("\n" + "="*70)
            print("[OK] COMPLETED!")
            print("="*70)
        
        another = input("\nProcess another file? (yes/no): ").strip().lower()
        if another not in ['yes', 'y']:
            print("Exiting...")
            break
