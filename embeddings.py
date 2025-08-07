import chromadb
from chromadb.config import Settings
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

try:
    from nomic import embed
    NOMIC_AVAILABLE = True
except ImportError:
    try:
        import nomic
        embed = nomic.embed
        NOMIC_AVAILABLE = True
    except (ImportError, AttributeError):
        NOMIC_AVAILABLE = False

import numpy as np
from typing import List, Dict, Optional
import os
import time
from utils import get_config, get_database_path, ensure_directory_exists

class EmbeddingManager:
    """Manages text chunking, embedding generation, and vector database operations."""
    
    def __init__(self, domain: str):
        self.config = get_config()
        self.domain = domain
        self.db_path = get_database_path(domain)
        ensure_directory_exists(self.db_path)
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=self.db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=f"{domain}_content",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Initialize text splitter
        if LANGCHAIN_AVAILABLE:
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.config['chunk_size'],
                chunk_overlap=self.config['chunk_overlap'],
                length_function=len,
                separators=["\n\n", "\n", " ", ""]
            )
        else:
            self.text_splitter = None
        
        # Initialize embedding model
        self.embedding_model = self.config['embedding_model']
        
    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks for processing."""
        print(f"Chunking text of length {len(text)} characters...")
        
        if LANGCHAIN_AVAILABLE and self.text_splitter:
            chunks = self.text_splitter.split_text(text)
        else:
            # Fallback chunking method
            chunks = self._simple_chunk_text(text)
        
        print(f"Created {len(chunks)} chunks")
        return chunks
    
    def _simple_chunk_text(self, text: str) -> List[str]:
        """Simple fallback text chunking when LangChain is not available."""
        chunk_size = self.config['chunk_size']
        chunk_overlap = self.config['chunk_overlap']
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            # Calculate end position
            end = start + chunk_size
            
            # If we're not at the end, try to break at a sentence or paragraph
            if end < text_length:
                # Look for natural break points
                for break_char in ['\n\n', '\n', '. ', '! ', '? ']:
                    break_pos = text.rfind(break_char, start, end)
                    if break_pos > start:
                        end = break_pos + len(break_char)
                        break
            
            # Extract chunk
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = max(start + 1, end - chunk_overlap)
        
        return chunks
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts using nomic-embed-text."""
        print(f"Generating embeddings for {len(texts)} chunks...")
        
        # Try Ollama's nomic-embed-text model first (fastest)
        try:
            import ollama
            client = ollama.Client(host=self.config['ollama_base_url'])
            embeddings_list = []
            
            for text in texts:
                response = client.embeddings(model='nomic-embed-text', prompt=text)
                embeddings_list.append(response['embedding'])
            
            print(f"Generated {len(embeddings_list)} embeddings using Ollama nomic-embed-text")
            return embeddings_list
            
        except Exception as e:
            print(f"Ollama nomic-embed-text not available: {str(e)}")
        
        # Try nomic API if available
        if NOMIC_AVAILABLE:
            try:
                # Use nomic embed for generating embeddings
                embeddings = embed.text(
                    texts=texts,
                    model=self.embedding_model,
                    task_type="search_document"
                )
                
                # Convert to list of lists
                embeddings_list = embeddings['embeddings'].tolist()
                print(f"Generated {len(embeddings_list)} embeddings using nomic API")
                return embeddings_list
                
            except Exception as e:
                print(f"Error generating embeddings with nomic API: {str(e)}")
                print("Falling back to sentence-transformers...")
        else:
            print("Nomic API not available, using fallback embedding method...")
        
        # Fallback to sentence-transformers
        return self._fallback_embeddings(texts)
    
    def _fallback_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Fallback embedding method using sentence-transformers."""
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('all-MiniLM-L6-v2')
            embeddings = model.encode(texts)
            return embeddings.tolist()
        except Exception as e:
            print(f"Fallback embedding failed: {str(e)}")
            # Return random embeddings as last resort
            return [np.random.rand(384).tolist() for _ in texts]
    
    def _clean_metadata(self, metadata: Optional[Dict]) -> Dict:
        """Clean metadata to ensure all values are acceptable for ChromaDB."""
        if not metadata:
            return {}
        
        cleaned = {}
        for key, value in metadata.items():
            if value is None:
                # Skip None values
                continue
            elif isinstance(value, (str, int, float, bool)):
                # These types are directly supported
                cleaned[key] = value
            elif isinstance(value, list):
                # Convert lists to comma-separated strings
                cleaned[key] = ', '.join(str(item) for item in value if item is not None)
            else:
                # Convert other types to strings
                cleaned[key] = str(value)
        
        return cleaned
    
    def store_embeddings(self, chunks: List[str], embeddings: List[List[float]], 
                        metadata: Optional[Dict] = None) -> None:
        """Store chunks and their embeddings in the vector database."""
        if not chunks or not embeddings:
            print("No chunks or embeddings to store")
            return
        
        print(f"Storing {len(chunks)} chunks in vector database...")
        
        # Clean metadata to ensure ChromaDB compatibility
        clean_metadata = self._clean_metadata(metadata)
        
        # Prepare data for ChromaDB
        ids = [f"chunk_{i}_{int(time.time())}" for i in range(len(chunks))]  # Make IDs unique
        documents = chunks
        metadatas = [clean_metadata.copy() for _ in chunks]
        
        # Add chunk-specific metadata
        for i, meta in enumerate(metadatas):
            meta['chunk_index'] = i
            meta['chunk_id'] = ids[i]
        
        try:
            # Add to collection
            self.collection.add(
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"Successfully stored {len(chunks)} chunks in database")
            
        except Exception as e:
            print(f"Error storing embeddings: {str(e)}")
            print(f"Metadata sample: {metadatas[0] if metadatas else 'None'}")
            raise
    
    def retrieve_similar_chunks(self, query: str, n_results: int = None) -> List[Dict]:
        """Retrieve the most similar chunks for a given query."""
        if n_results is None:
            n_results = self.config['max_retrieval_results']
        
        print(f"Retrieving {n_results} similar chunks for query...")
        
        # Generate embedding for the query
        try:
            query_embeddings = self.generate_embeddings([query])
        except Exception as e:
            print(f"Error generating query embeddings: {str(e)}")
            return []
        
        # Query the collection
        results = self.collection.query(
            query_embeddings=query_embeddings,
            n_results=n_results,
            include=['documents', 'metadatas', 'distances']
        )
        
        # Format results
        retrieved_chunks = []
        for i in range(len(results['documents'][0])):
            retrieved_chunks.append({
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i]
            })
        
        print(f"Retrieved {len(retrieved_chunks)} chunks")
        return retrieved_chunks
    
    def get_collection_info(self) -> Dict:
        """Get information about the current collection."""
        count = self.collection.count()
        return {
            'domain': self.domain,
            'chunk_count': count,
            'database_path': self.db_path
        }
    
    def clear_collection(self) -> None:
        """Clear all data from the collection."""
        print(f"Clearing collection for domain: {self.domain}")
        try:
            self.client.delete_collection(name=f"{self.domain}_content")
        except Exception as e:
            print(f"Note: {e}")  # Collection might not exist
        
        self.collection = self.client.create_collection(
            name=f"{self.domain}_content",
            metadata={"hnsw:space": "cosine"}
        )
        print("Collection cleared successfully")

def process_and_store_content(text: str, domain: str, metadata: Optional[Dict] = None) -> EmbeddingManager:
    """Process text content and store it in the vector database."""
    print(f"Processing content for domain: {domain}")
    
    # Initialize embedding manager
    embedding_manager = EmbeddingManager(domain)
    
    # Chunk the text
    chunks = embedding_manager.chunk_text(text)
    
    if not chunks:
        print("No chunks created from text")
        return embedding_manager
    
    # Generate embeddings
    embeddings = embedding_manager.generate_embeddings(chunks)
    
    # Store in database
    embedding_manager.store_embeddings(chunks, embeddings, metadata)
    
    return embedding_manager

if __name__ == "__main__":
    # Test the embedding manager
    test_text = "This is a test document. " * 100
    domain = "test_domain"
    
    manager = process_and_store_content(test_text, domain)
    info = manager.get_collection_info()
    print(f"Collection info: {info}")
    
    # Test retrieval
    results = manager.retrieve_similar_chunks("test document")
    print(f"Retrieved {len(results)} chunks") 