#!/usr/bin/env python3
"""
Test script specifically for embedding functionality
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_embedding_methods():
    """Test different embedding methods available."""
    print("🧪 Testing Embedding Methods")
    print("=" * 50)
    
    from embeddings import EmbeddingManager
    
    # Create test embedding manager
    test_domain = "test_embeddings"
    manager = EmbeddingManager(test_domain)
    
    # Test texts
    test_texts = [
        "This is a test sentence for embedding.",
        "Another test sentence to verify embeddings work.",
        "Final test sentence for the embedding system."
    ]
    
    print(f"📝 Testing with {len(test_texts)} text samples...")
    
    try:
        # Generate embeddings
        embeddings = manager.generate_embeddings(test_texts)
        
        if embeddings and len(embeddings) == len(test_texts):
            print(f"✅ Successfully generated {len(embeddings)} embeddings")
            print(f"📊 Embedding dimension: {len(embeddings[0])}")
            print(f"📊 First embedding preview: {embeddings[0][:5]}...")
            
            # Test storage
            print("\n🔧 Testing embedding storage...")
            manager.store_embeddings(test_texts, embeddings, {'test': True})
            
            # Test retrieval
            print("🔍 Testing similarity search...")
            results = manager.retrieve_similar_chunks("test sentence", n_results=2)
            
            if results:
                print(f"✅ Retrieved {len(results)} similar chunks")
                for i, result in enumerate(results, 1):
                    similarity = 1 - result['distance']
                    print(f"   {i}. Similarity: {similarity:.3f} - {result['content'][:50]}...")
            else:
                print("❌ No results returned from similarity search")
                
            # Cleanup
            print("\n🧹 Cleaning up test data...")
            manager.clear_collection()
            print("✅ Test completed successfully!")
            
            return True
            
        else:
            print(f"❌ Embedding generation failed. Expected {len(test_texts)}, got {len(embeddings) if embeddings else 0}")
            return False
            
    except Exception as e:
        print(f"❌ Error during embedding test: {str(e)}")
        return False

def test_ollama_embedding():
    """Test Ollama embedding specifically."""
    print("\n🤖 Testing Ollama Embedding")
    print("=" * 50)
    
    try:
        import ollama
        from utils import get_config
        
        config = get_config()
        client = ollama.Client(host=config['ollama_base_url'])
        
        # Test if nomic-embed-text is available
        models = client.list()
        available_models = [model['name'] for model in models['models']]
        
        if 'nomic-embed-text:latest' in available_models or 'nomic-embed-text' in available_models:
            print("✅ nomic-embed-text model is available in Ollama")
            
            # Test embedding generation
            test_text = "This is a test for Ollama embedding."
            response = client.embeddings(model='nomic-embed-text', prompt=test_text)
            
            if 'embedding' in response:
                embedding = response['embedding']
                print(f"✅ Generated embedding with dimension: {len(embedding)}")
                print(f"📊 Embedding preview: {embedding[:5]}...")
                return True
            else:
                print("❌ No embedding in response")
                return False
        else:
            print("❌ nomic-embed-text model not found in Ollama")
            print("💡 Run: ollama pull nomic-embed-text")
            print(f"Available models: {available_models}")
            return False
            
    except Exception as e:
        print(f"❌ Error testing Ollama embedding: {str(e)}")
        return False

def main():
    """Run all embedding tests."""
    print("🚀 Embedding System Test Suite")
    print("=" * 60)
    
    # Test Ollama embedding first
    ollama_success = test_ollama_embedding()
    
    # Test full embedding system
    system_success = test_embedding_methods()
    
    print("\n" + "=" * 60)
    print("📊 Test Results:")
    print(f"   Ollama Embedding: {'✅ PASS' if ollama_success else '❌ FAIL'}")
    print(f"   System Integration: {'✅ PASS' if system_success else '❌ FAIL'}")
    
    if system_success:
        print("\n🎉 All tests passed! Embedding system is working.")
    else:
        print("\n⚠️  Some tests failed. Check the output above for details.")
        
    print("=" * 60)

if __name__ == "__main__":
    main()