import os

# Base directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DOCS_DIR = os.path.join(DATA_DIR, 'docs')
CACHE_DIR = os.path.join(DATA_DIR, 'cache')
INDEX_DIR = os.path.join(DATA_DIR, 'index')

# Create directories if they don't exist
for dir_path in [DATA_DIR, DOCS_DIR, CACHE_DIR, INDEX_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Embedding model
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
EMBEDDING_DIM = 384  # Dimension for all-MiniLM-L6-v2

# Cache settings
CACHE_DB_PATH = os.path.join(CACHE_DIR, 'embeddings.db')

# FAISS index
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, 'documents.index')
FAISS_METADATA_PATH = os.path.join(INDEX_DIR, 'metadata.pkl')

# Search settings
DEFAULT_TOP_K = 5
MAX_TOP_K = 20

# Preprocessing
MIN_DOC_LENGTH = 50  # Minimum characters for a valid document
MAX_PREVIEW_LENGTH = 200  # Characters to show in preview