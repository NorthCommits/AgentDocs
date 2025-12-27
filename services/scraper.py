"""
Web scraping service for extracting content from documentation URLs.
"""

import time
import logging
import requests
from bs4 import BeautifulSoup
from typing import Optional, List, Dict
from urllib.parse import urlparse, urljoin, urldefrag
from collections import deque
import tiktoken
from config import (
    REQUEST_TIMEOUT, 
    MAX_RETRIES, 
    USER_AGENT,
    DEFAULT_MAX_PAGES,
    DEFAULT_MAX_DEPTH,
    CRAWL_DELAY,
    IGNORE_PATTERNS,
    IGNORE_EXTENSIONS
)


def _fetch_html(url: str) -> BeautifulSoup:
    """
    Fetch HTML content from a URL and return BeautifulSoup object.
    
    Args:
        url: The URL to fetch
        
    Returns:
        BeautifulSoup object of the page
        
    Raises:
        requests.RequestException: If the request fails after retries
    """
    headers = {"User-Agent": USER_AGENT}
    
    # Retry logic with exponential backoff
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            response.raise_for_status()
            
            # Check if response is too large (>5MB)
            if len(response.content) > 5 * 1024 * 1024:
                raise ValueError(f"Page too large (>5MB): {url}")
            
            return BeautifulSoup(response.content, "lxml")
        except requests.exceptions.RequestException as e:
            if attempt == MAX_RETRIES - 1:
                raise requests.exceptions.RequestException(
                    f"Failed to fetch {url} after {MAX_RETRIES} attempts: {str(e)}"
                )
            wait_time = 2 ** attempt
            time.sleep(wait_time)
    
    raise requests.exceptions.RequestException(f"Failed to fetch {url}")


def _count_tokens(text: str) -> int:
    """
    Count tokens in text using tiktoken.
    
    Args:
        text: Text to count tokens for
        
    Returns:
        Number of tokens
    """
    encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
    return len(encoding.encode(text))


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """
    Truncate text to a maximum number of tokens.
    
    Args:
        text: Text to truncate
        max_tokens: Maximum number of tokens
        
    Returns:
        Truncated text
    """
    encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
    tokens = encoding.encode(text)
    
    if len(tokens) <= max_tokens:
        return text
    
    # Truncate and decode back to text
    truncated_tokens = tokens[:max_tokens]
    return encoding.decode(truncated_tokens)


def _extract_content_from_soup(soup: BeautifulSoup, url: str) -> str:
    """
    Extract cleaned text content from a BeautifulSoup object.
    Validates token count and truncates if necessary.
    
    Args:
        soup: BeautifulSoup object
        url: URL for error messages
        
    Returns:
        Cleaned text content
        
    Raises:
        ValueError: If no content found
    """
    # Remove script and style tags
    for script in soup(["script", "style", "nav", "footer", "header"]):
        script.decompose()
    
    # Try to find main content in common documentation containers
    main_content = None
    
    # Priority order for finding main content
    selectors = [
        "article",
        "main",
        '[role="main"]',
        ".main-content",
        ".content",
        "#content",
        ".documentation",
        ".docs-content",
    ]
    
    for selector in selectors:
        main_content = soup.select_one(selector)
        if main_content:
            break
    
    # If no specific container found, use body but exclude navigation
    if not main_content:
        main_content = soup.find("body")
        if main_content:
            # Remove common navigation elements
            for nav in main_content.find_all(["nav", "header", "footer", "aside"]):
                nav.decompose()
    
    if not main_content:
        raise ValueError(f"No content found in {url}")
    
    # Extract text and clean it
    text = main_content.get_text(separator="\n", strip=True)
    
    # Clean up extra whitespace
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    cleaned_text = "\n".join(lines)
    
    if not cleaned_text or len(cleaned_text) < 100:
        raise ValueError(f"Insufficient content extracted from {url}")
    
    # Count tokens and validate/truncate if necessary
    token_count = _count_tokens(cleaned_text)
    
    # If page is very large (>50,000 tokens), truncate to 40,000 tokens
    if token_count > 50000:
        logging.warning(f"Page {url} is very large ({token_count:,} tokens), truncating to 40,000 tokens")
        cleaned_text = _truncate_to_tokens(cleaned_text, 40000)
    
    return cleaned_text


def scrape_url(url: str) -> str:
    """
    Scrape content from a documentation URL.
    
    Args:
        url: The URL to scrape
        
    Returns:
        Cleaned text content from the URL
        
    Raises:
        requests.RequestException: If the request fails after retries
        ValueError: If the URL is invalid or returns no content
    """
    soup = _fetch_html(url)
    return _extract_content_from_soup(soup, url)


def normalize_url(url: str) -> str:
    """
    Normalize URL by removing fragments and query parameters.
    
    Args:
        url: URL to normalize
        
    Returns:
        Normalized URL
    """
    # Remove fragments (#anchor)
    url, _ = urldefrag(url)
    
    # Remove query parameters (optional - commented out to preserve some context)
    # parsed = urlparse(url)
    # url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    
    # Remove trailing slash
    if url.endswith('/') and len(url) > 1:
        url = url.rstrip('/')
    
    return url


def extract_links(page_url: str, allowed_domain: str, soup: BeautifulSoup) -> List[str]:
    """
    Extract all internal links from a page.
    
    Args:
        page_url: The URL of the current page
        allowed_domain: Domain to restrict links to
        soup: BeautifulSoup object of the page
        
    Returns:
        List of normalized internal URLs
    """
    links = []
    base_domain = urlparse(allowed_domain).netloc
    
    # Find all anchor tags
    for anchor in soup.find_all('a', href=True):
        href = anchor.get('href')
        if not href:
            continue
        
        # Skip non-HTTP links
        if href.startswith(('mailto:', 'tel:', 'javascript:', '#')):
            continue
        
        # Convert relative URLs to absolute
        absolute_url = urljoin(page_url, href)
        
        # Normalize URL
        normalized = normalize_url(absolute_url)
        
        # Parse to check domain
        parsed = urlparse(normalized)
        
        # Check if same domain
        if parsed.netloc != base_domain:
            continue
        
        # Check if URL matches ignore patterns
        should_ignore = False
        for pattern in IGNORE_PATTERNS:
            if pattern in parsed.path:
                should_ignore = True
                break
        
        if should_ignore:
            continue
        
        # Check if URL has ignored extension
        path_lower = parsed.path.lower()
        if any(path_lower.endswith(ext) for ext in IGNORE_EXTENSIONS):
            continue
        
        # Add to links if not already present
        if normalized not in links:
            links.append(normalized)
    
    return links


def crawl_documentation(
    seed_url: str,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_depth: int = DEFAULT_MAX_DEPTH
) -> List[Dict[str, str]]:
    """
    Crawl documentation starting from seed_url using breadth-first search.
    
    Args:
        seed_url: Starting URL for crawling
        max_pages: Maximum number of pages to crawl
        max_depth: Maximum link depth to follow
        
    Returns:
        List of dictionaries with 'url', 'content', and 'depth' keys
    """
    # Parse seed domain
    seed_parsed = urlparse(seed_url)
    seed_domain = f"{seed_parsed.scheme}://{seed_parsed.netloc}"
    
    # Normalize seed URL
    normalized_seed = normalize_url(seed_url)
    
    # Initialize BFS structures
    queue = deque([(normalized_seed, 0)])  # (url, depth)
    visited = set()
    results = []
    
    # Breadth-first crawl
    while queue and len(visited) < max_pages:
        current_url, depth = queue.popleft()
        
        # Skip if already visited
        if current_url in visited:
            continue
        
        # Mark as visited
        visited.add(current_url)
        
        # Fetch and parse page
        try:
            soup = _fetch_html(current_url)
            content = _extract_content_from_soup(soup, current_url)
            
            results.append({
                'url': current_url,
                'content': content,
                'depth': depth
            })
            
            # Extract links if not at max depth
            if depth < max_depth:
                links = extract_links(current_url, seed_domain, soup)
                for link in links:
                    if link not in visited:
                        queue.append((link, depth + 1))
            
            # Rate limiting - delay between requests
            time.sleep(CRAWL_DELAY)
            
        except Exception as e:
            # Log error and continue with next URL
            logging.warning(f"Error crawling {current_url}: {str(e)}")
            continue
    
    return results

