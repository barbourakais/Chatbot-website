import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
import time
from urllib.parse import urljoin, urlparse
from utils import clean_text, validate_url

class WebScraper:
    """Advanced web scraper for extracting clean text content from websites with recursive link following."""
    
    def __init__(self, max_pages: int = 50, delay: float = 1.0, max_depth: int = 3):
        self.max_pages = max_pages
        self.delay = delay
        self.max_depth = max_depth
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        self.visited_urls = set()
        self.failed_urls = set()
        self.scraped_pages = []
        
    def scrape_single_page(self, url: str) -> Optional[Dict[str, str]]:
        """Scrape a single page and extract its content."""
        if not validate_url(url):
            print(f"Invalid URL: {url}")
            return None
            
        if url in self.visited_urls:
            return None
            
        try:
            print(f"Scraping: {url}")
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # Extract title
            title = ""
            title_tag = soup.find('title')
            if title_tag:
                title = clean_text(title_tag.get_text())
            
            # Extract main content
            content = ""
            
            # Try to find main content areas
            main_selectors = [
                'main',
                'article',
                '[role="main"]',
                '.content',
                '.main-content',
                '#content',
                '#main'
            ]
            
            main_content = None
            for selector in main_selectors:
                main_content = soup.select_one(selector)
                if main_content:
                    break
            
            if main_content:
                content = main_content.get_text()
            else:
                # Fallback to body content
                body = soup.find('body')
                if body:
                    content = body.get_text()
            
            # Clean the content
            content = clean_text(content)
            
            if not content.strip():
                print(f"No content found on {url}")
                return None
            
            self.visited_urls.add(url)
            
            return {
                'url': url,
                'title': title,
                'content': content,
                'timestamp': time.time()
            }
            
        except Exception as e:
            print(f"Error scraping {url}: {str(e)}")
            return None
    
    def _should_follow_link(self, url: str, base_url: str, link_patterns: List[str] = None) -> bool:
        """Determine if a link should be followed based on patterns and rules."""
        parsed_url = urlparse(url)
        parsed_base = urlparse(base_url)
        
        # Must be same domain
        if parsed_url.netloc != parsed_base.netloc:
            return False
        
        # Skip already visited or failed URLs
        if url in self.visited_urls or url in self.failed_urls:
            return False
        
        # Skip common non-content URLs
        skip_patterns = [
            '#', 'javascript:', 'mailto:', 'tel:', 'ftp:',
            '/search', '/login', '/signup', '/register',
            '/api/', '/assets/', '/static/', '/images/',
            '.pdf', '.jpg', '.png', '.gif', '.css', '.js'
        ]
        
        for pattern in skip_patterns:
            if pattern in url.lower():
                return False
        
        # If specific patterns provided, URL must match at least one
        if link_patterns:
            return any(pattern in url for pattern in link_patterns)
        
        return True
    
    def _extract_links(self, soup: BeautifulSoup, current_url: str, base_url: str, 
                      link_patterns: List[str] = None) -> List[str]:
        """Extract valid internal links from a page."""
        links = []
        
        # Find all links
        for link in soup.find_all('a', href=True):
            href = link['href'].strip()
            if not href:
                continue
            
            # Convert to absolute URL
            full_url = urljoin(current_url, href)
            
            # Remove fragments
            if '#' in full_url:
                full_url = full_url.split('#')[0]
            
            # Check if we should follow this link
            if self._should_follow_link(full_url, base_url, link_patterns):
                links.append(full_url)
        
        return list(set(links))  # Remove duplicates
    
    def scrape_website_recursive(self, base_url: str, link_patterns: List[str] = None) -> List[Dict[str, str]]:
        """Recursively scrape a website following internal links."""
        if not validate_url(base_url):
            raise ValueError(f"Invalid URL: {base_url}")
        
        print(f"🚀 Starting recursive scrape of: {base_url}")
        if link_patterns:
            print(f"📋 Following links matching: {link_patterns}")
        print(f"⚙️  Max pages: {self.max_pages}, Max depth: {self.max_depth}")
        
        # Initialize with base URL at depth 0
        urls_to_scrape = [(base_url, 0)]  # (url, depth)
        
        while urls_to_scrape and len(self.scraped_pages) < self.max_pages:
            current_url, depth = urls_to_scrape.pop(0)
            
            # Skip if already visited
            if current_url in self.visited_urls:
                continue
            
            # Skip if too deep
            if depth > self.max_depth:
                continue
            
            print(f"📄 Scraping ({len(self.scraped_pages)+1}/{self.max_pages}) depth {depth}: {current_url}")
            
            # Scrape the current page
            page_data = self.scrape_single_page(current_url)
            if page_data:
                page_data['depth'] = depth
                page_data['scraped_at'] = time.time()
                self.scraped_pages.append(page_data)
                print(f"✅ Successfully scraped: {page_data.get('title', 'No title')[:50]}")
                
                # Extract links if we haven't reached max depth
                if depth < self.max_depth and len(self.scraped_pages) < self.max_pages:
                    try:
                        response = self.session.get(current_url, timeout=10)
                        soup = BeautifulSoup(response.content, 'html.parser')
                        
                        # Extract valid links
                        new_links = self._extract_links(soup, current_url, base_url, link_patterns)
                        
                        # Add new links to queue
                        for link in new_links:
                            if len(urls_to_scrape) + len(self.scraped_pages) < self.max_pages:
                                urls_to_scrape.append((link, depth + 1))
                        
                        if new_links:
                            print(f"🔗 Found {len(new_links)} new links to explore")
                        
                    except Exception as e:
                        print(f"❌ Error extracting links from {current_url}: {str(e)}")
            else:
                self.failed_urls.add(current_url)
            
            # Add delay to be respectful
            time.sleep(self.delay)
        
        print(f"\n🎉 Recursive scraping completed!")
        print(f"📊 Successfully scraped: {len(self.scraped_pages)} pages")
        print(f"📊 Failed URLs: {len(self.failed_urls)}")
        print(f"📊 Total visited: {len(self.visited_urls)}")
        
        return self.scraped_pages
    
    def scrape_website(self, base_url: str) -> List[Dict[str, str]]:
        """Legacy method - uses recursive scraping for better coverage."""
        return self.scrape_website_recursive(base_url)
    
    def get_text_content(self, scraped_pages: List[Dict[str, str]]) -> str:
        """Combine all scraped content into a single text string."""
        combined_text = []
        
        for page in scraped_pages:
            if page['title']:
                combined_text.append(f"# {page['title']}")
            combined_text.append(page['content'])
            combined_text.append("\n" + "="*50 + "\n")  # Separator
        
        return "\n".join(combined_text)

def scrape_website_content(url: str, max_pages: int = 5) -> str:
    """Convenience function to scrape a website and return combined text content."""
    scraper = WebScraper(max_pages=max_pages)
    scraped_pages = scraper.scrape_website(url)
    return scraper.get_text_content(scraped_pages)

def scrape_documentation_site(base_url: str, doc_patterns: List[str] = None, 
                             max_pages: int = 50, max_depth: int = 3) -> str:
    """
    Specialized function for scraping documentation sites with comprehensive coverage.
    
    Args:
        base_url: Starting URL (e.g., "https://nextjs.org/docs")
        doc_patterns: URL patterns to follow (e.g., ["/docs/", "/guide/"])
        max_pages: Maximum number of pages to scrape
        max_depth: Maximum link depth to follow
    
    Returns:
        Combined text content from all scraped pages
    """
    scraper = WebScraper(max_pages=max_pages, delay=0.5, max_depth=max_depth)
    
    # If no patterns specified, try to infer from base URL
    if doc_patterns is None:
        parsed_url = urlparse(base_url)
        if '/docs' in parsed_url.path:
            doc_patterns = ['/docs/']
        elif '/guide' in parsed_url.path:
            doc_patterns = ['/guide/']
        elif '/documentation' in parsed_url.path:
            doc_patterns = ['/documentation/']
        else:
            # No specific pattern, scrape everything from the domain
            doc_patterns = None
    
    print(f"🔍 Scraping documentation site with patterns: {doc_patterns}")
    scraped_pages = scraper.scrape_website_recursive(base_url, doc_patterns)
    
    return scraper.get_text_content(scraped_pages)

def scrape_nextjs_docs() -> str:
    """Example function to scrape NextJS documentation comprehensively."""
    return scrape_documentation_site(
        base_url="https://nextjs.org/docs",
        doc_patterns=["/docs/"],
        max_pages=100,
        max_depth=4
    )

if __name__ == "__main__":
    # Test the scraper
    test_url = "https://example.com"
    content = scrape_website_content(test_url)
    print(f"Scraped content length: {len(content)} characters")
    print("First 500 characters:")
    print(content[:500]) 