import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from tqdm import tqdm
from .cache_manager import CacheManager

class EmbeddingGenerator:
    """Generates embeddings with caching support."""
    
    def __init__(self, model_name: str, cache_manager: CacheManager):
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.cache_manager = cache_manager
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
    
    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        embedding = self.model.encode(text, convert_to_numpy=True)
        # Normalize embedding for cosine similarity
        embedding = embedding / np.linalg.norm(embedding)
        return embedding
    
    def embed_documents(self, documents: List[Dict], force_regenerate: bool = False) -> Dict[str, np.ndarray]:
        """
        Generate embeddings for all documents with caching.
        
        Args:
            documents: List of document dictionaries
            force_regenerate: If True, regenerate all embeddings ignoring cache
        
        Returns:
            Dictionary mapping doc_id to embedding
        """
        embeddings = {}
        to_embed = []
        
        print(f"Processing {len(documents)} documents...")
        
        # Check cache for each document
        for doc in tqdm(documents, desc="Checking cache"):
            doc_id = doc['doc_id']
            doc_hash = doc['hash']
            
            if not force_regenerate:
                cached_embedding = self.cache_manager.get_embedding(doc_id, doc_hash)
                
                if cached_embedding is not None:
                    embeddings[doc_id] = cached_embedding
                    continue
            
            # Document needs embedding
            to_embed.append(doc)
        
        # Generate new embeddings
        if to_embed:
            print(f"Generating {len(to_embed)} new embeddings...")
            
            texts = [doc['text'] for doc in to_embed]
            
            # Batch encoding for efficiency
            new_embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=True,
                batch_size=32
            )
            
            # Normalize embeddings
            new_embeddings = new_embeddings / np.linalg.norm(new_embeddings, axis=1, keepdims=True)
            
            # Save to cache and results
            for doc, embedding in zip(to_embed, new_embeddings):
                doc_id = doc['doc_id']
                embeddings[doc_id] = embedding
                self.cache_manager.save_embedding(doc_id, embedding, doc['hash'])
        
        print(f"Total embeddings: {len(embeddings)}")
        print(f"From cache: {len(embeddings) - len(to_embed)}")
        print(f"Newly generated: {len(to_embed)}")
        
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a search query."""
        return self.embed_text(query)