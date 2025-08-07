import ollama
from typing import List, Dict, Optional
from utils import get_config, format_chunks_for_display

class RAGPipeline:
    """RAG pipeline that combines retrieval and generation using Ollama."""
    
    def __init__(self, embedding_manager):
        self.config = get_config()
        self.embedding_manager = embedding_manager
        
        # Initialize Ollama client
        self.ollama_client = ollama.Client(host=self.config['ollama_base_url'])
        self.model = self.config['ollama_model']
        
        # Verify Ollama connection
        self._verify_ollama_connection()
    
    def _verify_ollama_connection(self):
        """Verify that Ollama is running and the model is available."""
        try:
            # Check if Ollama is running
            models = self.ollama_client.list()
            available_models = [model['name'] for model in models['models']]
            
            if self.model not in available_models:
                print(f"Warning: Model '{self.model}' not found in available models: {available_models}")
                print("Available models:", available_models)
                print("Please pull the model using: ollama pull", self.model)
                
                # Try to use the first available model as fallback
                if available_models:
                    self.model = available_models[0]
                    print(f"Using fallback model: {self.model}")
                else:
                    raise Exception("No models available in Ollama")
            
            print(f"Connected to Ollama with model: {self.model}")
            
        except Exception as e:
            print(f"Error connecting to Ollama: {str(e)}")
            print("Please ensure Ollama is running and the model is pulled")
            raise
    
    def generate_answer(self, query: str, context_chunks: List[Dict]) -> Dict:
        """Generate an answer using the retrieved context chunks."""
        if not context_chunks:
            return {
                'answer': "I don't have enough information to answer your question. Please try scraping a website first.",
                'context_used': [],
                'confidence': 'low'
            }
        
        # Prepare context from retrieved chunks
        context_text = "\n\n".join([chunk['content'] for chunk in context_chunks])
        
        # Create prompt for the LLM
        prompt = self._create_prompt(query, context_text)
        
        try:
            # Generate response using Ollama
            response = self.ollama_client.generate(
                model=self.model,
                prompt=prompt,
                options={
                    'temperature': 0.7,
                    'top_p': 0.9,
                    'max_tokens': 1000
                }
            )
            
            answer = response['response'].strip()
            
            return {
                'answer': answer,
                'context_used': context_chunks,
                'confidence': self._assess_confidence(context_chunks),
                'model_used': self.model
            }
            
        except Exception as e:
            print(f"Error generating answer: {str(e)}")
            return {
                'answer': f"Sorry, I encountered an error while generating the answer: {str(e)}",
                'context_used': context_chunks,
                'confidence': 'error',
                'model_used': self.model
            }
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create a prompt for the LLM with context and query."""
        prompt = f"""You are a helpful AI assistant that gives CLEAR and DIRECT answers based on the provided context.

Context:
{context}

Question: {query}

Instructions:
- Give a CLEAR and DIRECT answer first
- Start with the main point immediately
- Be precise and specific
- Use bullet points or numbered lists when helpful
- Avoid long introductions or explanations unless necessary
- If the context doesn't contain the answer, say "The context doesn't contain information about [topic]"

Answer:"""
        
        return prompt
    
    def _assess_confidence(self, context_chunks: List[Dict]) -> str:
        """Assess confidence based on the quality of retrieved chunks."""
        if not context_chunks:
            return 'low'
        
        # Calculate average distance (lower is better)
        avg_distance = sum(chunk['distance'] for chunk in context_chunks) / len(context_chunks)
        
        if avg_distance < 0.3:
            return 'high'
        elif avg_distance < 0.6:
            return 'medium'
        else:
            return 'low'
    
    def answer_question(self, query: str, n_results: int = None) -> Dict:
        """Complete RAG pipeline: retrieve relevant chunks and generate answer."""
        print(f"Processing question: {query}")
        
        # Retrieve relevant chunks
        context_chunks = self.embedding_manager.retrieve_similar_chunks(query, n_results)
        
        if not context_chunks:
            return {
                'answer': "I don't have enough information to answer your question. Please try scraping a website first.",
                'context_used': [],
                'confidence': 'low',
                'model_used': self.model
            }
        
        print(f"Retrieved {len(context_chunks)} relevant chunks")
        
        # Generate answer
        result = self.generate_answer(query, context_chunks)
        
        return result
    
    def get_system_info(self) -> Dict:
        """Get information about the RAG system."""
        collection_info = self.embedding_manager.get_collection_info()
        
        return {
            'embedding_model': self.config['embedding_model'],
            'llm_model': self.model,
            'ollama_url': self.config['ollama_base_url'],
            'collection_info': collection_info,
            'chunk_size': self.config['chunk_size'],
            'chunk_overlap': self.config['chunk_overlap']
        }

def create_rag_pipeline(embedding_manager) -> RAGPipeline:
    """Create a RAG pipeline with the given embedding manager."""
    return RAGPipeline(embedding_manager)

if __name__ == "__main__":
    # Test the RAG pipeline
    from embeddings import EmbeddingManager
    
    # Create a test embedding manager
    test_manager = EmbeddingManager("test_domain")
    
    # Create RAG pipeline
    rag = create_rag_pipeline(test_manager)
    
    # Test question answering
    test_query = "What is this about?"
    result = rag.answer_question(test_query)
    
    print(f"Question: {test_query}")
    print(f"Answer: {result['answer']}")
    print(f"Confidence: {result['confidence']}") 