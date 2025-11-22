import sqlite3
import pickle
import numpy as np
from datetime import datetime
from typing import Optional, Dict, List

class CacheManager:
    """Manages embedding cache using SQLite."""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize the SQLite database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS embeddings (
                doc_id TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                hash TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def get_embedding(self, doc_id: str, doc_hash: str) -> Optional[np.ndarray]:
        """
        Retrieve cached embedding if it exists and hash matches.
        Returns None if not found or hash mismatch.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT embedding, hash FROM embeddings WHERE doc_id = ?',
            (doc_id,)
        )
        
        result = cursor.fetchone()
        conn.close()
        
        if result is None:
            return None
        
        cached_embedding, cached_hash = result
        
        # Check if hash matches (document hasn't changed)
        if cached_hash != doc_hash:
            return None
        
        # Deserialize embedding
        embedding = pickle.loads(cached_embedding)
        return embedding
    
    def save_embedding(self, doc_id: str, embedding: np.ndarray, doc_hash: str):
        """Save or update an embedding in the cache."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Serialize embedding
        embedding_blob = pickle.dumps(embedding)
        timestamp = datetime.now().isoformat()
        
        cursor.execute('''
            INSERT OR REPLACE INTO embeddings (doc_id, embedding, hash, updated_at)
            VALUES (?, ?, ?, ?)
        ''', (doc_id, embedding_blob, doc_hash, timestamp))
        
        conn.commit()
        conn.close()
    
    def get_all_embeddings(self) -> Dict[str, np.ndarray]:
        """Retrieve all cached embeddings."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT doc_id, embedding FROM embeddings')
        results = cursor.fetchall()
        conn.close()
        
        embeddings = {}
        for doc_id, embedding_blob in results:
            embeddings[doc_id] = pickle.loads(embedding_blob)
        
        return embeddings
    
    def get_cache_stats(self) -> Dict:
        """Get statistics about the cache."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM embeddings')
        count = cursor.fetchone()[0]
        
        cursor.execute('SELECT updated_at FROM embeddings ORDER BY updated_at DESC LIMIT 1')
        result = cursor.fetchone()
        last_updated = result[0] if result else None
        
        conn.close()
        
        return {
            'cached_embeddings': count,
            'last_updated': last_updated
        }
    
    def clear_cache(self):
        """Clear all cached embeddings."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM embeddings')
        conn.commit()
        conn.close()
    
    def delete_embedding(self, doc_id: str):
        """Delete a specific embedding from cache."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM embeddings WHERE doc_id = ?', (doc_id,))
        conn.commit()
        conn.close()