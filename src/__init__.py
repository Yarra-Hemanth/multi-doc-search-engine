"""
Multi-Document Embedding Search Engine

A lightweight search engine using FAISS and Sentence Transformers.
"""

__version__ = "1.0.0"
__author__ = "Hemanth Yarra"

from .preprocessor import DocumentPreprocessor
from .cache_manager import CacheManager
from .embedder import EmbeddingGenerator
from .search_engine import SearchEngine

__all__ = [
    'DocumentPreprocessor',
    'CacheManager', 
    'EmbeddingGenerator',
    'SearchEngine'
]