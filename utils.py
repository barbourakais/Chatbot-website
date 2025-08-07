import os
import re
from typing import List, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def get_config():
    """Get configuration from environment variables with defaults."""
    return {
        'ollama_base_url': os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434'),
        'ollama_model': os.getenv('OLLAMA_MODEL', 'llama3.2:3b'),
        'chunk_size': int(os.getenv('CHUNK_SIZE', '1000')),
        'chunk_overlap': int(os.getenv('CHUNK_OVERLAP', '200')),
        'embedding_model': os.getenv('EMBEDDING_MODEL', 'nomic-embed-text'),
        'max_retrieval_results': int(os.getenv('MAX_RETRIEVAL_RESULTS', '5'))
    }

def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
    # Normalize whitespace
    text = ' '.join(text.split())
    return text.strip()

def extract_domain(url: str) -> str:
    """Extract domain name from URL for database naming."""
    import urllib.parse
    parsed = urllib.parse.urlparse(url)
    domain = parsed.netloc.replace('www.', '').replace('.', '_')
    return domain

def format_chunks_for_display(chunks: List[str]) -> str:
    """Format retrieved chunks for display in the UI."""
    formatted = []
    for i, chunk in enumerate(chunks, 1):
        formatted.append(f"**Chunk {i}:**\n{chunk[:200]}...")
    return "\n\n".join(formatted)

def validate_url(url: str) -> bool:
    """Validate if the provided URL is properly formatted."""
    import urllib.parse
    try:
        result = urllib.parse.urlparse(url)
        return all([result.scheme, result.netloc])
    except:
        return False

def get_database_path(domain: str) -> str:
    """Get the path for the Chroma database for a specific domain."""
    return f"./chroma_db/{domain}"

def ensure_directory_exists(path: str):
    """Ensure a directory exists, create if it doesn't."""
    os.makedirs(path, exist_ok=True) 