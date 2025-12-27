# AgentDocs

A CLI-based documentation Q&A system using Microsoft's AutoGen framework with GroupChat pattern. The system ingests documentation from URLs, stores them in a vector database, and uses multiple AI agents collaborating in a group chat to provide accurate, context-aware answers.

## Features

- **Documentation Ingestion**: Scrape and ingest documentation from multiple URLs
- **Vector Storage**: Store documentation chunks with embeddings in ChromaDB
- **Multi-Agent Collaboration**: Four specialized agents work together to answer questions:
  - **Router Agent**: Determines if questions are related to ingested documentation
  - **Retriever Agent**: Searches vector database for relevant chunks
  - **Analyst Agent**: Evaluates and filters retrieved chunks
  - **Synthesizer Agent**: Generates comprehensive answers with citations
- **Beautiful CLI**: Rich formatted output with progress bars and colored panels

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd AgentDocs
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up your OpenAI API key:
   - Create a `.env` file in the project root
   - Add your OpenAI API key:
```
OPENAI_API_KEY=sk-your-api-key-here
```

## Usage

### Ingest Documentation

Ingest one or more documentation URLs:

```bash
python main.py ingest https://react.dev/learn https://react.dev/reference/react
```

The system will:
- Fetch HTML content from each URL
- Extract and clean the main content
- Chunk the text into manageable pieces (1000 tokens per chunk)
- Generate embeddings using OpenAI's `text-embedding-3-small` model
- Store chunks with metadata in ChromaDB

**Example Output:**
```
📥 Ingesting documentation...

  ✓ Fetched: https://react.dev/learn (245.3 KB)
  ✓ Extracted 187 chunks
  ✓ Stored in vector database

✅ Ingestion complete!
   Total URLs processed: 1/1
   Total chunks stored: 187
   Database location: ./data/chroma_db/
```

### Query Documentation

Ask questions about the ingested documentation:

```bash
python main.py query "How do I use useState hook?"
```

The system will:
1. Router Agent checks if the question is related to documentation
2. Retriever Agent searches for relevant chunks
3. Analyst Agent filters and evaluates chunks
4. Synthesizer Agent generates a comprehensive answer

**Example Output:**
```
🤖 Starting multi-agent collaboration...

┌─ Router Agent ─────────────────────────────┐
│ ✓ Question is related to documentation     │
│ Proceeding with retrieval...               │
└────────────────────────────────────────────┘

┌─ Retriever Agent ──────────────────────────┐
│ 🔍 Searching vector database...            │
│ ✓ Found 5 relevant chunks                  │
└────────────────────────────────────────────┘

┌─ Analyst Agent ────────────────────────────┐
│ 📊 Analyzing retrieved chunks...           │
│ ✓ Filtered to 3 most relevant chunks       │
└────────────────────────────────────────────┘

┌─ Synthesizer Agent ────────────────────────┐
│ 📝 Generating comprehensive answer...      │
└────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📖 ANSWER:

The useState hook is a fundamental React hook that lets you add state 
to function components...

📚 Sources:
- https://react.dev/learn/state
- https://react.dev/reference/react/useState

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✨ Answered in 8.3 seconds
```

## Project Architecture

### High-Level Flow

```
User Question 
    ↓
GroupChatManager (orchestrates agents)
    ↓
├─ Router Agent (decides if query is answerable from docs)
├─ Retriever Agent (searches vector DB for relevant chunks)
├─ Analyst Agent (analyzes retrieved chunks for relevance)
└─ Synthesizer Agent (generates final answer with citations)
    ↓
Final Answer to User
```

### Agent Roles

#### Router Agent
- **Role**: Determines if the question is related to ingested documentation
- **Behavior**: If question is off-topic, politely declines; otherwise, passes to Retriever

#### Retriever Agent
- **Role**: Searches the vector database for relevant documentation chunks
- **Behavior**: Retrieves top-k most relevant chunks based on semantic similarity
- **Output**: Returns retrieved chunks with metadata (source URL, section)

#### Analyst Agent
- **Role**: Evaluates retrieved chunks for relevance and quality
- **Behavior**: Filters out irrelevant chunks, identifies best sources
- **Output**: Refined list of relevant chunks

#### Synthesizer Agent
- **Role**: Generates the final answer based on analyzed chunks
- **Behavior**: Synthesizes information, cites sources, provides clear explanations
- **Output**: Final answer with citations to source URLs

### Directory Structure

```
AgentDocs/
├── .env                    # OpenAI API key (not in git)
├── .gitignore
├── README.md
├── requirements.txt
├── main.py                 # CLI entry point
├── config.py               # Configuration settings
├── agents/
│   ├── __init__.py
│   ├── router_agent.py     # Router agent definition
│   ├── retriever_agent.py  # Retriever agent definition
│   ├── analyst_agent.py    # Analyst agent definition
│   └── synthesizer_agent.py # Synthesizer agent definition
├── services/
│   ├── __init__.py
│   ├── scraper.py          # Web scraping logic
│   ├── chunker.py          # Text chunking logic
│   └── vector_store.py      # ChromaDB operations
├── data/
│   └── chroma_db/          # ChromaDB storage (auto-created)
└── logs/
    └── app.log             # Application logs
```

## Technical Stack

- **pyautogen**: Multi-agent orchestration framework
- **chromadb**: Vector database for embeddings
- **beautifulsoup4**: HTML parsing for web scraping
- **openai**: OpenAI API client for embeddings and LLM
- **tiktoken**: Token counting for chunking
- **click**: CLI framework
- **rich**: Beautiful terminal output

## Configuration

All configuration is stored in `config.py`:

- **Models**: GPT-4 for agents, text-embedding-3-small for embeddings
- **Chunking**: 1000 tokens per chunk with 100 token overlap
- **Retrieval**: Top 5 chunks by default
- **ChromaDB**: Persistent storage in `./data/chroma_db/`

## Error Handling

The system handles various edge cases:

- **Missing API Key**: Clear error message if `.env` file is missing or invalid
- **Invalid URLs**: Graceful handling of 404s, network errors, timeouts
- **Empty Documentation**: Warns user if scraping returns no content
- **Off-Topic Questions**: Router agent politely declines unrelated questions
- **No Retrieved Chunks**: Synthesizer indicates when information is unavailable
- **API Rate Limits**: Retry logic with exponential backoff

## Troubleshooting

### "OPENAI_API_KEY not found" Error
- Ensure `.env` file exists in the project root
- Verify the API key is correctly formatted: `OPENAI_API_KEY=sk-...`

### "No content found" Error
- The URL might require JavaScript rendering (not supported)
- Try a different URL or check if the page is accessible
- Some sites may block automated scraping

### "No relevant chunks found"
- Ensure you've ingested documentation first using the `ingest` command
- Try rephrasing your question
- Check if the question is related to the ingested documentation

### ChromaDB Errors
- Ensure write permissions in the `data/` directory
- Try deleting `data/chroma_db/` and re-ingesting if corrupted

## Examples

### Example 1: Ingesting React Documentation
```bash
python main.py ingest https://react.dev/learn https://react.dev/reference/react
```

### Example 2: Querying Documentation
```bash
python main.py query "How do I use useEffect hook?"
python main.py query "What is the difference between useState and useReducer?"
```

### Example 3: Off-Topic Question
```bash
python main.py query "What's the weather today?"
```

The Router Agent will detect this is off-topic and decline politely.

## Development

### Code Quality
- Type hints on all functions
- Docstrings for all classes and functions
- PEP 8 style guidelines
- Small, focused functions

### Logging
Application logs are written to `logs/app.log` for debugging agent conversations and errors.

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

