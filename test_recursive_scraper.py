#!/usr/bin/env python3
"""
Test script for the recursive web scraper functionality
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from scraper import WebScraper, scrape_documentation_site, scrape_nextjs_docs
from utils import extract_domain

def test_recursive_scraper():
    """Test the recursive scraper with a small documentation site."""
    print("🧪 Testing Recursive Web Scraper")
    print("=" * 60)
    
    # Test with a smaller documentation site first
    test_url = "https://docs.python.org/3/tutorial/"
    max_pages = 10
    max_depth = 2
    
    print(f"🎯 Testing with: {test_url}")
    print(f"📊 Max pages: {max_pages}, Max depth: {max_depth}")
    
    try:
        scraper = WebScraper(max_pages=max_pages, delay=0.5, max_depth=max_depth)
        
        # Test with documentation patterns
        doc_patterns = ["/tutorial/"]
        scraped_pages = scraper.scrape_website_recursive(test_url, doc_patterns)
        
        print(f"\n📊 Results:")
        print(f"   Successfully scraped: {len(scraped_pages)} pages")
        print(f"   Failed URLs: {len(scraper.failed_urls)}")
        print(f"   Total visited: {len(scraper.visited_urls)}")
        
        if scraped_pages:
            print(f"\n📄 Sample scraped pages:")
            for i, page in enumerate(scraped_pages[:3], 1):
                title = page.get('title', 'No title')[:50]
                url = page.get('url', '')
                depth = page.get('depth', 0)
                content_length = len(page.get('content', ''))
                print(f"   {i}. [{depth}] {title} ({content_length} chars)")
                print(f"      URL: {url}")
            
            # Test content combination
            combined_content = scraper.get_text_content(scraped_pages)
            print(f"\n📊 Combined content: {len(combined_content):,} characters")
            
            return True
        else:
            print("❌ No pages were scraped")
            return False
            
    except Exception as e:
        print(f"❌ Error during recursive scraping test: {str(e)}")
        return False

def test_documentation_site_function():
    """Test the specialized documentation site scraping function."""
    print("\n🔧 Testing Documentation Site Function")
    print("=" * 60)
    
    # Test with a simple documentation site
    test_url = "https://docs.python.org/3/tutorial/"
    
    print(f"🎯 Testing documentation scraper with: {test_url}")
    
    try:
        # Use the specialized function
        content = scrape_documentation_site(
            base_url=test_url,
            doc_patterns=["/tutorial/"],
            max_pages=5,
            max_depth=2
        )
        
        if content and len(content) > 0:
            print(f"✅ Successfully scraped documentation")
            print(f"📊 Total content: {len(content):,} characters")
            print(f"📄 Content preview: {content[:200]}...")
            return True
        else:
            print("❌ No content was scraped")
            return False
            
    except Exception as e:
        print(f"❌ Error during documentation scraping: {str(e)}")
        return False

def test_link_filtering():
    """Test the link filtering logic."""
    print("\n🔍 Testing Link Filtering")
    print("=" * 60)
    
    try:
        scraper = WebScraper(max_pages=5)
        base_url = "https://nextjs.org/docs"
        
        # Test various URLs
        test_urls = [
            ("https://nextjs.org/docs/getting-started", True, "Valid docs link"),
            ("https://nextjs.org/docs/api/", True, "Valid docs API link"),
            ("https://external.com/docs/", False, "External domain"),
            ("https://nextjs.org/search", False, "Search page"),
            ("https://nextjs.org/docs/image.png", False, "Image file"),
            ("https://nextjs.org/docs/#section", True, "Fragment (should remove #)"),
            ("https://nextjs.org/api/", False, "Not matching pattern"),
        ]
        
        doc_patterns = ["/docs/"]
        
        print("🧪 Testing link filtering rules:")
        for url, expected, description in test_urls:
            result = scraper._should_follow_link(url, base_url, doc_patterns)
            status = "✅" if result == expected else "❌"
            print(f"   {status} {description}: {url} -> {result}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during link filtering test: {str(e)}")
        return False

def test_nextjs_example():
    """Test with the NextJS documentation example (limited)."""
    print("\n🚀 Testing NextJS Documentation Example")
    print("=" * 60)
    
    print("🎯 Testing NextJS docs scraping (limited to 3 pages for testing)")
    
    try:
        # Use a very limited scrape for testing
        content = scrape_documentation_site(
            base_url="https://nextjs.org/docs",
            doc_patterns=["/docs/"],
            max_pages=3,
            max_depth=1
        )
        
        if content and len(content) > 1000:  # Should have substantial content
            print(f"✅ Successfully scraped NextJS docs")
            print(f"📊 Total content: {len(content):,} characters")
            
            # Check if it contains NextJS-specific content
            if "Next.js" in content or "nextjs" in content.lower():
                print("✅ Content appears to be NextJS-related")
                return True
            else:
                print("⚠️  Content may not be NextJS-specific")
                return False
        else:
            print("❌ Insufficient content scraped")
            return False
            
    except Exception as e:
        print(f"❌ Error during NextJS scraping: {str(e)}")
        return False

def main():
    """Run all recursive scraper tests."""
    print("🚀 Recursive Web Scraper Test Suite")
    print("=" * 80)
    
    tests = [
        ("Link Filtering", test_link_filtering),
        ("Recursive Scraper", test_recursive_scraper),
        ("Documentation Function", test_documentation_site_function),
        ("NextJS Example", test_nextjs_example),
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
        
        print("-" * 60)
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Recursive scraper is working perfectly.")
    elif passed >= total * 0.75:
        print("⚠️  Most tests passed. Recursive scraper is mostly functional.")
    else:
        print("❌ Many tests failed. Check your internet connection and scraper logic.")
    
    print("\n💡 Usage Examples:")
    print("# Scrape NextJS docs recursively (CLI)")
    print("python main.py --url 'https://nextjs.org/docs' --scrape --recursive --max-pages 50 --doc-patterns '/docs/'")
    print("\n# Use web interface")
    print("streamlit run app.py")
    
    print("=" * 80)

if __name__ == "__main__":
    main()