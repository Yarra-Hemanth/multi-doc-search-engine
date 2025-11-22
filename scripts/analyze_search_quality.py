"""
Analyze search quality and test different queries.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.embedder import EmbeddingGenerator
from src.cache_manager import CacheManager
from src.search_engine import SearchEngine

def test_queries():
    """Test various queries and analyze results."""
    
    # Initialize components
    print("Loading search engine...")
    cache_manager = CacheManager(config.CACHE_DB_PATH)
    embedder = EmbeddingGenerator(config.EMBEDDING_MODEL, cache_manager)
    search_engine = SearchEngine(config.EMBEDDING_DIM)
    search_engine.load_index(config.FAISS_INDEX_PATH, config.FAISS_METADATA_PATH)
    
    # Test queries
    test_cases = [
        "How do computer algorithms render 3D graphics?",
        "computer graphics rendering",
        "3D graphics programming",
        "space shuttle missions",
        "baseball game statistics",
        "quantum physics theory",
        "motorcycle maintenance tips",
        "encryption algorithms security",
    ]
    
    print("\n" + "="*70)
    print("SEARCH QUALITY ANALYSIS")
    print("="*70)
    
    for query in test_cases:
        print(f"\n🔍 Query: '{query}'")
        print("-" * 70)
        
        # Search
        query_embedding = embedder.embed_query(query)
        results = search_engine.search(query_embedding, query, top_k=5)
        
        if results:
            # Show top result
            top = results[0]
            print(f"✅ Top Match: {top['doc_id']}")
            print(f"   Score: {top['score']:.2%} ({top['score']:.4f})")
            print(f"   Keywords: {', '.join(top['overlapping_keywords'][:5])}")
            print(f"   Preview: {top['preview'][:150]}...")
            
            # Show score distribution
            scores = [r['score'] for r in results]
            print(f"\n   Score Distribution:")
            print(f"   Top-1: {scores[0]:.2%}")
            print(f"   Top-5 Avg: {sum(scores)/len(scores):.2%}")
            
            # Quality assessment
            if scores[0] >= 0.70:
                quality = "🟢 EXCELLENT"
            elif scores[0] >= 0.50:
                quality = "🟡 GOOD"
            elif scores[0] >= 0.30:
                quality = "🟠 FAIR"
            else:
                quality = "🔴 WEAK"
            
            print(f"   Quality: {quality}")
        else:
            print("❌ No results found")
    
    print("\n" + "="*70)
    print("RECOMMENDATIONS:")
    print("="*70)
    print("""
1. Queries matching dataset topics (comp.graphics, sci.space, rec.sport) 
   will give 60-80% matches.

2. Generic or complex queries might give 40-60% matches but still relevant.

3. Try more specific queries like:
   - "computer graphics display" 
   - "space shuttle launch"
   - "baseball statistics"

4. Check the category in doc_id (e.g., doc_00123_comp.graphics.txt) to see
   which category your results come from.
    """)

if __name__ == '__main__':
    test_queries()