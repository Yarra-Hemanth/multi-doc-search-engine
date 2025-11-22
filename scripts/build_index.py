"""
Build the FAISS index from documents.
This should be run after downloading the dataset.
"""
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.preprocessor import DocumentPreprocessor
from src.cache_manager import CacheManager
from src.embedder import EmbeddingGenerator
from src.search_engine import SearchEngine

def build_index():
    """Build the complete search index."""
    print("=" * 60)
    print("Building Document Search Index")
    print("=" * 60)
    
    # Step 1: Load and preprocess documents
    print("\n[1/4] Loading and preprocessing documents...")
    preprocessor = DocumentPreprocessor(config.DOCS_DIR, min_length=config.MIN_DOC_LENGTH)
    documents = preprocessor.load_all_documents()
    
    if not documents:
        print("Error: No documents found!")
        print(f"Please ensure text files are in: {config.DOCS_DIR}")
        return
    
    stats = preprocessor.get_document_stats(documents)
    print(f"\nDocument Statistics:")
    print(f"  Total documents: {stats['total_docs']}")
    print(f"  Avg length: {stats['avg_length']:.0f} chars")
    print(f"  Min length: {stats['min_length']} chars")
    print(f"  Max length: {stats['max_length']} chars")
    
    # Step 2: Generate embeddings with caching
    print("\n[2/4] Generating embeddings (with caching)...")
    cache_manager = CacheManager(config.CACHE_DB_PATH)
    embedder = EmbeddingGenerator(config.EMBEDDING_MODEL, cache_manager)
    
    embeddings = embedder.embed_documents(documents, force_regenerate=False)
    
    # Step 3: Build FAISS index
    print("\n[3/4] Building FAISS index...")
    search_engine = SearchEngine(config.EMBEDDING_DIM)
    search_engine.build_index(embeddings, documents)
    
    # Step 4: Save index
    print("\n[4/4] Saving index to disk...")
    search_engine.save_index(config.FAISS_INDEX_PATH, config.FAISS_METADATA_PATH)
    
    print("\n" + "=" * 60)
    print("Index built successfully!")
    print("=" * 60)
    print(f"\nYou can now start the API with: python run.py")
    
    # Test search
    print("\n" + "=" * 60)
    print("Testing search functionality...")
    print("=" * 60)
    
    test_query = "computer graphics"
    print(f"\nTest query: '{test_query}'")
    
    query_embedding = embedder.embed_query(test_query)
    results = search_engine.search(query_embedding, test_query, top_k=3)
    
    print(f"\nTop 3 results:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['doc_id']}")
        print(f"   Score: {result['score']:.4f}")
        print(f"   Preview: {result['preview'][:100]}...")
        print(f"   Keywords: {', '.join(result['overlapping_keywords'])}")

if __name__ == '__main__':
    build_index()