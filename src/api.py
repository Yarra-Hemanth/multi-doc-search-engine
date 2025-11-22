from flask import Flask, request, jsonify, render_template
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.embedder import EmbeddingGenerator
from src.cache_manager import CacheManager
from src.search_engine import SearchEngine

app = Flask(__name__, 
            template_folder=os.path.join(config.BASE_DIR, 'templates'),
            static_folder=os.path.join(config.BASE_DIR, 'static'))

# Initialize components
cache_manager = CacheManager(config.CACHE_DB_PATH)
embedder = EmbeddingGenerator(config.EMBEDDING_MODEL, cache_manager)
search_engine = SearchEngine(config.EMBEDDING_DIM)

# Load the index
try:
    search_engine.load_index(config.FAISS_INDEX_PATH, config.FAISS_METADATA_PATH)
    print("Search engine loaded successfully!")
except Exception as e:
    print(f"Warning: Could not load index: {e}")
    print("Please run scripts/build_index.py first")

@app.route('/')
def home():
    """Render the search interface."""
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    """
    Search endpoint.
    
    Expected JSON input:
    {
        "query": "search query text",
        "top_k": 5  (optional, default: 5)
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({
                'error': 'Missing required field: query'
            }), 400
        
        query = data['query'].strip()
        if not query:
            return jsonify({
                'error': 'Query cannot be empty'
            }), 400
        
        top_k = data.get('top_k', config.DEFAULT_TOP_K)
        top_k = min(top_k, config.MAX_TOP_K)  # Cap at maximum
        
        # Generate query embedding
        query_embedding = embedder.embed_query(query)
        
        # Search
        results = search_engine.search(query_embedding, query, top_k=top_k)
        
        return jsonify({
            'query': query,
            'top_k': top_k,
            'num_results': len(results),
            'results': results
        })
    
    except Exception as e:
        return jsonify({
            'error': f'Search failed: {str(e)}'
        }), 500

@app.route('/stats', methods=['GET'])
def stats():
    """Get statistics about the search engine."""
    try:
        cache_stats = cache_manager.get_cache_stats()
        
        index_stats = {
            'total_documents': search_engine.index.ntotal if search_engine.index else 0,
            'embedding_dimension': config.EMBEDDING_DIM
        }
        
        return jsonify({
            'cache': cache_stats,
            'index': index_stats,
            'model': config.EMBEDDING_MODEL
        })
    
    except Exception as e:
        return jsonify({
            'error': f'Failed to get stats: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'index_loaded': search_engine.index is not None
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)