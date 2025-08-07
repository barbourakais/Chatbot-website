#!/usr/bin/env python3
"""
Test script to verify the metadata fix works correctly
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_metadata_cleaning():
    """Test the metadata cleaning functionality."""
    print("🧪 Testing Metadata Cleaning")
    print("=" * 50)
    
    from embeddings import EmbeddingManager
    
    # Create test embedding manager
    test_domain = "test_metadata"
    manager = EmbeddingManager(test_domain)
    
    # Test metadata with various problematic values
    test_metadata = {
        'source_url': 'https://example.com',
        'scraped_pages': 5,
        'recursive': True,
        'doc_patterns': ['/docs/', '/guide/'],  # List
        'max_depth': 3,
        'invalid_none': None,  # None value
        'nested_dict': {'key': 'value'},  # Dict (will be converted to string)
        'boolean_value': False,
        'float_value': 3.14
    }
    
    print(f"Original metadata: {test_metadata}")
    
    # Clean the metadata
    cleaned = manager._clean_metadata(test_metadata)
    print(f"Cleaned metadata: {cleaned}")
    
    # Verify all values are acceptable
    for key, value in cleaned.items():
        if not isinstance(value, (str, int, float, bool)):
            print(f"❌ Invalid type for {key}: {type(value)}")
            return False
        if value is None:
            print(f"❌ None value found for {key}")
            return False
    
    print("✅ All metadata values are ChromaDB-compatible")
    return True

def test_full_embedding_storage():
    """Test the full embedding storage process with problematic metadata."""
    print("\n🔧 Testing Full Embedding Storage")
    print("=" * 50)
    
    from embeddings import EmbeddingManager
    
    # Create test embedding manager
    test_domain = "test_storage"
    manager = EmbeddingManager(test_domain)
    
    # Test data
    test_texts = ["This is a test document.", "Another test document."]
    
    # Problematic metadata (similar to what recursive scraper might produce)
    test_metadata = {
        'source_url': 'https://nextjs.org/docs',
        'scraped_pages': 50,
        'recursive': True,
        'doc_patterns': ['/docs/'],  # List that caused the issue
        'max_depth': 3,
        'some_none_value': None,  # None value that caused the issue
    }
    
    try:
        # Generate embeddings
        embeddings = manager.generate_embeddings(test_texts)
        
        # Store with problematic metadata
        manager.store_embeddings(test_texts, embeddings, test_metadata)
        
        print("✅ Successfully stored embeddings with cleaned metadata")
        
        # Test retrieval
        results = manager.retrieve_similar_chunks("test document")
        if results:
            print(f"✅ Successfully retrieved {len(results)} chunks")
            print(f"Sample metadata: {results[0].get('metadata', {})}")
        
        # Cleanup
        manager.clear_collection()
        print("✅ Cleanup completed")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during storage: {str(e)}")
        return False

def main():
    """Run metadata fix tests."""
    print("🚀 Metadata Fix Test Suite")
    print("=" * 60)
    
    tests = [
        ("Metadata Cleaning", test_metadata_cleaning),
        ("Full Storage Process", test_full_embedding_storage),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
                print(f"\n✅ {test_name} PASSED")
            else:
                print(f"\n❌ {test_name} FAILED")
        except Exception as e:
            print(f"\n❌ {test_name} FAILED with exception: {e}")
        
        print("-" * 50)
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Metadata issue is fixed.")
        print("\n💡 You can now run recursive scraping without metadata errors:")
        print("python main.py --url 'https://nextjs.org/docs' --scrape --recursive --max-pages 20 --doc-patterns '/docs/'")
    else:
        print("❌ Some tests failed. Check the error messages above.")
    
    print("=" * 60)

if __name__ == "__main__":
    main()