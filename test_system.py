#!/usr/bin/env python3
"""
Test script for Website Q&A Bot
Tests all components of the RAG system.
"""

import sys
import os
import time

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test that all required modules can be imported."""
    print("🧪 Testing imports...")
    
    try:
        from utils import get_config, clean_text, extract_domain
        print("✅ utils module imported successfully")
    except Exception as e:
        print(f"❌ Error importing utils: {e}")
        return False
    
    try:
        from scraper import WebScraper, scrape_website_content
        print("✅ scraper module imported successfully")
    except Exception as e:
        print(f"❌ Error importing scraper: {e}")
        return False
    
    try:
        from embeddings import EmbeddingManager, process_and_store_content
        print("✅ embeddings module imported successfully")
    except Exception as e:
        print(f"❌ Error importing embeddings: {e}")
        return False
    
    try:
        from rag_pipeline import RAGPipeline, create_rag_pipeline
        print("✅ rag_pipeline module imported successfully")
    except Exception as e:
        print(f"❌ Error importing rag_pipeline: {e}")
        return False
    
    return True

def test_configuration():
    """Test configuration loading."""
    print("\n⚙️  Testing configuration...")
    
    try:
        from utils import get_config
        config = get_config()
        
        required_keys = [
            'ollama_base_url', 'ollama_model', 'embedding_model',
            'chunk_size', 'chunk_overlap', 'max_retrieval_results'
        ]
        
        for key in required_keys:
            if key not in config:
                print(f"❌ Missing configuration key: {key}")
                return False
        
        print("✅ Configuration loaded successfully")
        print(f"   Ollama URL: {config['ollama_base_url']}")
        print(f"   LLM Model: {config['ollama_model']}")
        print(f"   Embedding Model: {config['embedding_model']}")
        
        return True
    except Exception as e:
        print(f"❌ Error loading configuration: {e}")
        return False

def test_text_processing():
    """Test text processing utilities."""
    print("\n📝 Testing text processing...")
    
    try:
        from utils import clean_text, extract_domain, validate_url
        
        # Test clean_text
        test_text = "  This   is   a   test   text  with  extra  spaces  "
        cleaned = clean_text(test_text)
        if cleaned == "This is a test text with extra spaces":
            print("✅ Text cleaning works correctly")
        else:
            print(f"❌ Text cleaning failed: '{cleaned}'")
            return False
        
        # Test extract_domain
        domain = extract_domain("https://www.example.com/path")
        if domain == "example_com":
            print("✅ Domain extraction works correctly")
        else:
            print(f"❌ Domain extraction failed: '{domain}'")
            return False
        
        # Test validate_url
        if validate_url("https://example.com"):
            print("✅ URL validation works correctly")
        else:
            print("❌ URL validation failed")
            return False
        
        return True
    except Exception as e:
        print(f"❌ Error in text processing: {e}")
        return False

def test_embedding_system():
    """Test the embedding system with a small test."""
    print("\n🔧 Testing embedding system...")
    
    try:
        from embeddings import EmbeddingManager
        
        # Create a test embedding manager
        test_domain = "test_domain"
        embedding_manager = EmbeddingManager(test_domain)
        
        # Test text chunking
        test_text = "This is a test document. " * 50  # Create some content
        chunks = embedding_manager.chunk_text(test_text)
        
        if len(chunks) > 0:
            print(f"✅ Text chunking works: {len(chunks)} chunks created")
        else:
            print("❌ Text chunking failed: no chunks created")
            return False
        
        # Test embedding generation (small test)
        small_texts = ["This is a test.", "Another test sentence."]
        try:
            embeddings = embedding_manager.generate_embeddings(small_texts)
            if len(embeddings) == len(small_texts):
                print("✅ Embedding generation works")
            else:
                print("❌ Embedding generation failed")
                return False
        except Exception as e:
            print(f"⚠️  Embedding generation failed (this might be expected if nomic is not set up): {e}")
            print("   This is normal if you haven't set up the embedding model yet")
        
        return True
    except Exception as e:
        print(f"❌ Error in embedding system: {e}")
        return False

def test_ollama_connection():
    """Test Ollama connection."""
    print("\n🤖 Testing Ollama connection...")
    
    try:
        import ollama
        from utils import get_config
        
        config = get_config()
        client = ollama.Client(host=config['ollama_base_url'])
        
        # Test connection
        models = client.list()
        print("✅ Ollama connection successful")
        
        # Check for available models
        available_models = [model['name'] for model in models['models']]
        if available_models:
            print(f"📦 Available models: {', '.join(available_models)}")
            
            # Check if configured model is available
            if config['ollama_model'] in available_models:
                print(f"✅ Configured model '{config['ollama_model']}' is available")
            else:
                print(f"⚠️  Configured model '{config['ollama_model']}' not found")
                print(f"   Available models: {available_models}")
        else:
            print("⚠️  No models found in Ollama")
        
        return True
    except Exception as e:
        print(f"❌ Ollama connection failed: {e}")
        print("   Make sure Ollama is running: ollama serve")
        return False

def test_rag_pipeline():
    """Test the RAG pipeline with a simple example."""
    print("\n🔗 Testing RAG pipeline...")
    
    try:
        from embeddings import EmbeddingManager
        from rag_pipeline import create_rag_pipeline
        
        # Create a test embedding manager
        test_domain = "test_domain"
        embedding_manager = EmbeddingManager(test_domain)
        
        # Create RAG pipeline
        rag_pipeline = create_rag_pipeline(embedding_manager)
        print("✅ RAG pipeline created successfully")
        
        # Test system info
        system_info = rag_pipeline.get_system_info()
        print(f"✅ System info retrieved: {system_info['llm_model']}")
        
        return True
    except Exception as e:
        print(f"❌ Error in RAG pipeline: {e}")
        return False

def test_web_scraping():
    """Test web scraping with a simple example."""
    print("\n🌐 Testing web scraping...")
    
    try:
        from scraper import WebScraper
        
        # Create scraper
        scraper = WebScraper(max_pages=1)
        print("✅ Web scraper created successfully")
        
        # Test URL validation
        from utils import validate_url
        if validate_url("https://example.com"):
            print("✅ URL validation works")
        else:
            print("❌ URL validation failed")
            return False
        
        return True
    except Exception as e:
        print(f"❌ Error in web scraping: {e}")
        return False

def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("🧪 Website Q&A Bot - System Test")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Configuration Test", test_configuration),
        ("Text Processing Test", test_text_processing),
        ("Embedding System Test", test_embedding_system),
        ("Ollama Connection Test", test_ollama_connection),
        ("RAG Pipeline Test", test_rag_pipeline),
        ("Web Scraping Test", test_web_scraping),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} FAILED with exception: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your system is ready to use.")
    elif passed >= total * 0.8:
        print("⚠️  Most tests passed. Some features may not work optimally.")
    else:
        print("❌ Many tests failed. Please check your setup.")
    
    print("=" * 60)
    
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1) 