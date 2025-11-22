import faiss
import numpy as np
import pickle
from typing import List, Dict, Tuple
from collections import Counter
import re

class SearchEngine:
    """FAISS-based vector search engine with ranking explanation."""
    
    def __init__(self, embedding_dim: int):
        self.embedding_dim = embedding_dim
        self.index = None
        self.doc_ids = []
        self.documents = {}
    
    def build_index(self, embeddings: Dict[str, np.ndarray], documents: List[Dict]):
        """Build FAISS index from embeddings."""
        print("Building FAISS index...")
        
        # Store document metadata
        self.documents = {doc['doc_id']: doc for doc in documents}
        self.doc_ids = list(embeddings.keys())
        
        # Create embedding matrix
        embedding_matrix = np.array([embeddings[doc_id] for doc_id in self.doc_ids])
        embedding_matrix = embedding_matrix.astype('float32')
        
        # Use IndexFlatIP for inner product (cosine similarity with normalized vectors)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embedding_matrix)
        
        print(f"Index built with {self.index.ntotal} documents")
    
    def save_index(self, index_path: str, metadata_path: str):
        """Save FAISS index and metadata to disk."""
        faiss.write_index(self.index, index_path)
        
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'doc_ids': self.doc_ids,
                'documents': self.documents
            }, f)
        
        print(f"Index saved to {index_path}")
    
    def load_index(self, index_path: str, metadata_path: str):
        """Load FAISS index and metadata from disk."""
        self.index = faiss.read_index(index_path)
        
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            self.doc_ids = data['doc_ids']
            self.documents = data['documents']
        
        print(f"Index loaded with {self.index.ntotal} documents")
    
    def _extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """Extract important keywords from text."""
        # Simple keyword extraction: remove stop words and get most common words
        stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                         'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
                         'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                         'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this',
                         'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'])
        
        words = re.findall(r'\b\w+\b', text.lower())
        filtered_words = [w for w in words if w not in stop_words and len(w) > 2]
        
        word_counts = Counter(filtered_words)
        return [word for word, _ in word_counts.most_common(top_n)]
    
    def _calculate_keyword_overlap(self, query: str, doc_text: str) -> Tuple[List[str], float]:
        """Calculate keyword overlap between query and document."""
        query_keywords = set(self._extract_keywords(query, top_n=20))
        doc_keywords = set(self._extract_keywords(doc_text, top_n=50))
        
        overlapping = list(query_keywords.intersection(doc_keywords))
        overlap_ratio = len(overlapping) / len(query_keywords) if query_keywords else 0
        
        return overlapping, overlap_ratio
    
    def _get_explanation(self, query: str, doc: Dict, similarity_score: float) -> Dict:
        """Generate explanation for why a document was matched."""
        overlapping_keywords, overlap_ratio = self._calculate_keyword_overlap(query, doc['text'])
        
        # Length normalization (prefer documents of moderate length)
        avg_length = 1000  # Approximate average document length
        length_score = 1.0 - abs(doc['length'] - avg_length) / (2 * avg_length)
        length_score = max(0, min(1, length_score))
        
        return {
            'similarity_score': float(similarity_score),
            'overlapping_keywords': overlapping_keywords[:5],  # Top 5 overlapping keywords
            'keyword_overlap_ratio': float(overlap_ratio),
            'document_length': doc['length'],
            'length_normalization_score': float(length_score),
            'explanation': self._generate_explanation_text(
                similarity_score, overlapping_keywords, overlap_ratio
            )
        }
    
    def _generate_explanation_text(self, similarity_score: float, keywords: List[str], overlap: float) -> str:
        """Generate human-readable explanation."""
        explanation = f"Matched with {similarity_score:.2%} semantic similarity. "
        
        if keywords:
            explanation += f"Shares keywords: {', '.join(keywords[:3])}. "
        
        if overlap > 0.5:
            explanation += "High keyword overlap. "
        elif overlap > 0.25:
            explanation += "Moderate keyword overlap. "
        else:
            explanation += "Matched primarily through semantic understanding. "
        
        return explanation
    
    def search(self, query_embedding: np.ndarray, query_text: str, top_k: int = 5) -> List[Dict]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query embedding vector
            query_text: Original query text
            top_k: Number of results to return
        
        Returns:
            List of result dictionaries with scores and explanations
        """
        if self.index is None:
            raise ValueError("Index not built or loaded")
        
        # Search FAISS index
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        scores, indices = self.index.search(query_embedding, top_k)
        
        # Prepare results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # No more results
                break
            
            doc_id = self.doc_ids[idx]
            doc = self.documents[doc_id]
            
            # Generate preview
            preview = doc['text'][:200] + ('...' if len(doc['text']) > 200 else '')
            
            # Get explanation
            explanation = self._get_explanation(query_text, doc, score)
            
            result = {
                'doc_id': doc_id,
                'score': float(score),
                'preview': preview,
                'length': doc['length'],
                **explanation
            }
            
            results.append(result)
        
        return results