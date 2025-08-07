#!/usr/bin/env python3
"""
Website Q&A Bot - Main CLI Application
A RAG-based system for asking questions about website content using local LLMs.
"""

import argparse
import sys
from typing import Optional
from scraper import scrape_website_content, scrape_documentation_site
from embeddings import process_and_store_content, EmbeddingManager
from rag_pipeline import create_rag_pipeline
from utils import extract_domain, validate_url, get_config

def scrape_and_index_website(url: str, max_pages: int = 5, recursive: bool = False, 
                             doc_patterns: list = None, max_depth: int = 3) -> EmbeddingManager:
    """Scrape a website and store its content in the vector database."""
    print(f"🚀 Starting to scrape and index website: {url}")
    
    # Validate URL
    if not validate_url(url):
        raise ValueError(f"Invalid URL: {url}")
    
    # Extract domain for database naming
    domain = extract_domain(url)
    print(f"📁 Using domain: {domain}")
    
    # Scrape website content
    if recursive:
        print("🔄 Using recursive scraping for comprehensive coverage...")
        content = scrape_documentation_site(url, doc_patterns, max_pages, max_depth)
    else:
        print("🌐 Using standard scraping...")
        content = scrape_website_content(url, max_pages)
    
    if not content.strip():
        raise ValueError("No content found on the website")
    
    print(f"📄 Scraped {len(content)} characters of content")
    
    # Process and store content
    print("🔧 Processing and storing content...")
    embedding_manager = process_and_store_content(
        text=content,
        domain=domain,
        metadata={
            'source_url': url, 
            'scraped_pages': max_pages,
            'recursive': recursive,
            'doc_patterns': doc_patterns,
            'max_depth': max_depth if recursive else 1
        }
    )
    
    # Get collection info
    info = embedding_manager.get_collection_info()
    print(f"✅ Successfully indexed {info['chunk_count']} chunks for domain: {domain}")
    
    return embedding_manager

def answer_question(query: str, domain: str) -> dict:
    """Answer a question using the RAG pipeline."""
    print(f"🤔 Processing question: {query}")
    
    # Initialize embedding manager for the domain
    embedding_manager = EmbeddingManager(domain)
    
    # Check if we have data for this domain
    info = embedding_manager.get_collection_info()
    if info['chunk_count'] == 0:
        return {
            'answer': f"No data found for domain '{domain}'. Please scrape a website first using: python main.py --url <website> --scrape",
            'confidence': 'none',
            'context_used': []
        }
    
    # Create RAG pipeline
    rag_pipeline = create_rag_pipeline(embedding_manager)
    
    # Answer the question
    result = rag_pipeline.answer_question(query)
    
    return result

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Website Q&A Bot - Ask questions about website content using RAG and local LLMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic website scraping
  python main.py --url "https://example.com" --scrape
  
  # Recursive documentation scraping (recommended for docs)
  python main.py --url "https://nextjs.org/docs" --scrape --recursive --max-pages 50 --doc-patterns "/docs/"
  
  # Scrape multiple documentation sections
  python main.py --url "https://react.dev/learn" --scrape --recursive --doc-patterns "/learn/" "/reference/" --max-depth 4
  
  # Ask questions about scraped content
  python main.py --query "What is Next.js?" --domain nextjs_org
  python main.py --query "How to create components?" --domain react_dev
  
  # Get system information
  python main.py --info
        """
    )
    
    parser.add_argument(
        '--url',
        type=str,
        help='URL of the website to scrape'
    )
    
    parser.add_argument(
        '--scrape',
        action='store_true',
        help='Scrape and index the website content'
    )
    
    parser.add_argument(
        '--query',
        type=str,
        help='Question to ask about the website content'
    )
    
    parser.add_argument(
        '--domain',
        type=str,
        help='Domain name for the database (auto-extracted from URL if not provided)'
    )
    
    parser.add_argument(
        '--max-pages',
        type=int,
        default=5,
        help='Maximum number of pages to scrape (default: 5)'
    )
    
    parser.add_argument(
        '--recursive',
        action='store_true',
        help='Use recursive scraping to follow internal links comprehensively'
    )
    
    parser.add_argument(
        '--doc-patterns',
        type=str,
        nargs='*',
        help='URL patterns to follow when using recursive scraping (e.g., /docs/ /guide/)'
    )
    
    parser.add_argument(
        '--max-depth',
        type=int,
        default=3,
        help='Maximum link depth to follow in recursive mode (default: 3)'
    )
    
    parser.add_argument(
        '--info',
        action='store_true',
        help='Show system information and available models'
    )
    
    args = parser.parse_args()
    
    # Show system information
    if args.info:
        config = get_config()
        print("🔧 System Information:")
        print(f"  Ollama URL: {config['ollama_base_url']}")
        print(f"  LLM Model: {config['ollama_model']}")
        print(f"  Embedding Model: {config['embedding_model']}")
        print(f"  Chunk Size: {config['chunk_size']}")
        print(f"  Chunk Overlap: {config['chunk_overlap']}")
        print(f"  Max Retrieval Results: {config['max_retrieval_results']}")
        return
    
    # Scrape and index website
    if args.url and args.scrape:
        try:
            embedding_manager = scrape_and_index_website(
                url=args.url, 
                max_pages=args.max_pages,
                recursive=args.recursive,
                doc_patterns=args.doc_patterns,
                max_depth=args.max_depth
            )
            domain = embedding_manager.domain
            print(f"\n✅ Website successfully scraped and indexed!")
            print(f"📊 Domain: {domain}")
            print(f"📊 Chunks: {embedding_manager.get_collection_info()['chunk_count']}")
            if args.recursive:
                print(f"📊 Scraping mode: Recursive (depth: {args.max_depth})")
                if args.doc_patterns:
                    print(f"📊 URL patterns: {args.doc_patterns}")
            print(f"\n💡 You can now ask questions using:")
            print(f"   python main.py --query 'Your question here' --domain {domain}")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            sys.exit(1)
    
    # Answer question
    elif args.query:
        if not args.domain:
            print("❌ Error: --domain is required when asking questions")
            print("💡 Use --info to see available domains or scrape a website first")
            sys.exit(1)
        
        try:
            result = answer_question(args.query, args.domain)
            
            print(f"\n🤖 Answer:")
            print(f"   {result['answer']}")
            print(f"\n📊 Confidence: {result['confidence']}")
            print(f"📊 Model: {result.get('model_used', 'unknown')}")
            
            if result.get('context_used'):
                print(f"📄 Context chunks used: {len(result['context_used'])}")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            sys.exit(1)
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main() 