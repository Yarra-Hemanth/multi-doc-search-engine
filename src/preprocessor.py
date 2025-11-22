import os
import re
import hashlib
from typing import List, Dict
from tqdm import tqdm

class DocumentPreprocessor:
    """Handles document loading, cleaning, and metadata extraction."""
    
    def __init__(self, docs_dir: str, min_length: int = 50):
        self.docs_dir = docs_dir
        self.min_length = min_length
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text."""
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    @staticmethod
    def compute_hash(text: str) -> str:
        """Compute SHA-256 hash of text for cache validation."""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
    
    def load_document(self, filepath: str) -> Dict:
        """Load a single document and extract metadata."""
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                raw_text = f.read()
            
            cleaned_text = self.clean_text(raw_text)
            
            # Skip documents that are too short
            if len(cleaned_text) < self.min_length:
                return None
            
            doc_id = os.path.splitext(os.path.basename(filepath))[0]
            
            return {
                'doc_id': doc_id,
                'filepath': filepath,
                'text': cleaned_text,
                'raw_text': raw_text,
                'length': len(cleaned_text),
                'hash': self.compute_hash(cleaned_text)
            }
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None
    
    def load_all_documents(self) -> List[Dict]:
        """Load all text documents from the docs directory."""
        documents = []
        
        # Find all .txt files
        txt_files = []
        for root, dirs, files in os.walk(self.docs_dir):
            for file in files:
                if file.endswith('.txt'):
                    txt_files.append(os.path.join(root, file))
        
        print(f"Found {len(txt_files)} text files")
        
        # Load documents with progress bar
        for filepath in tqdm(txt_files, desc="Loading documents"):
            doc = self.load_document(filepath)
            if doc:
                documents.append(doc)
        
        print(f"Successfully loaded {len(documents)} documents")
        return documents
    
    def get_document_stats(self, documents: List[Dict]) -> Dict:
        """Get statistics about loaded documents."""
        if not documents:
            return {}
        
        lengths = [doc['length'] for doc in documents]
        
        return {
            'total_docs': len(documents),
            'avg_length': sum(lengths) / len(lengths),
            'min_length': min(lengths),
            'max_length': max(lengths),
            'total_chars': sum(lengths)
        }