"""
Configuration settings for the AgentDocs application.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Model Configuration
OPENAI_MODEL = "gpt-4"
EMBEDDING_MODEL = "text-embedding-3-small"
TEMPERATURE = 0.7

# Chunking Configuration
CHUNK_SIZE = 800  # tokens (reduced from 1000 to stay well under 8192 limit)
CHUNK_OVERLAP = 100  # tokens
MAX_CHUNK_SIZE = 800  # Maximum chunk size in tokens
MIN_CHUNK_SIZE = 100  # Minimum chunk size in tokens

# Retrieval Configuration
TOP_K_CHUNKS = 5

# ChromaDB Configuration
BASE_DIR = Path(__file__).parent
CHROMA_PERSIST_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "documentation_chunks"

# Scraping Configuration
REQUEST_TIMEOUT = 30  # seconds
MAX_RETRIES = 3
USER_AGENT = "DocuChatAI-Crawler/1.0 (Educational Project)"

# Crawling Configuration
DEFAULT_MAX_PAGES = 100  # Maximum pages to crawl
DEFAULT_MAX_DEPTH = 3    # Maximum link depth
CRAWL_DELAY = 0.5        # Seconds between requests

# URL Filtering
IGNORE_PATTERNS = ['/search', '/login', '/signup', '/privacy', '/terms', '/cookie', '/logout']
IGNORE_EXTENSIONS = ['.pdf', '.zip', '.jpg', '.png', '.gif', '.mp4', '.avi', '.mp3', '.exe', '.dmg']

# OpenAI API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

