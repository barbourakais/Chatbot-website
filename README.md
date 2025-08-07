# Website Q&A Bot with RAG and Ollama

A local Retrieval-Augmented Generation (RAG) pipeline that allows you to ask natural language questions about the content of any website. This project uses web scraping, embedding-based retrieval, and a locally hosted language model via Ollama.

## Features

✅ **Web Scraping**: Extract clean text content from any website  
✅ **Text Chunking**: Split content into manageable pieces for processing  
✅ **Embedding Generation**: Use nomic-embed-text model for semantic embeddings  
✅ **Vector Database**: Store embeddings in local Chroma database  
✅ **Content Retrieval**: Find relevant content for user queries  
✅ **Local LLM**: Answer questions using Ollama with fast models  

## Prerequisites

1. **Python 3.8+** installed
2. **Ollama** installed and running locally
3. **A fast model** pulled in Ollama (recommended: `llama3.2:3b` or `qwen2.5:3b`)

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd RAG
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

   **Note**: If you encounter dependency conflicts, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for solutions.

3. Install and start Ollama:
   - Download from [ollama.ai](https://ollama.ai)
   - Pull a fast model and embedding model:
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
# or use different models
ollama pull qwen2.5:3b
```

## Usage

### Command Line Interface

1. **Scrape and index a website (basic)**:
```bash
python main.py --url "https://example.com" --scrape
```

2. **Scrape documentation sites recursively (recommended)**:
```bash
python main.py --url "https://nextjs.org/docs" --scrape --recursive --max-pages 50 --doc-patterns "/docs/"
```

3. **Ask questions**:
```bash
python main.py --query "What is Next.js?" --domain nextjs_org
```

#### Advanced Scraping Options

- `--recursive`: Enable recursive link following for comprehensive coverage
- `--max-pages`: Maximum number of pages to scrape (default: 5, recommend 50+ for docs)
- `--max-depth`: Maximum link depth to follow (default: 3)
- `--doc-patterns`: URL patterns to follow (e.g., `/docs/` `/guide/` `/api/`)

### Web Interface

Run the Streamlit web app:
```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

## Project Structure

```
RAG/
├── main.py              # Main CLI application
├── app.py               # Streamlit web interface
├── scraper.py           # Web scraping functionality
├── embeddings.py        # Embedding generation and storage
├── rag_pipeline.py      # RAG pipeline implementation
├── utils.py             # Utility functions
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## How It Works

1. **Web Scraping**: Advanced recursive scraping with BeautifulSoup to extract clean text from HTML
2. **Link Following**: Intelligently follows internal documentation links for comprehensive coverage
3. **Text Processing**: Splits content into chunks using LangChain text splitters with fallback
4. **Embedding Generation**: Creates semantic embeddings using Ollama's nomic-embed-text
5. **Vector Storage**: Stores embeddings in local Chroma database
6. **Retrieval**: Finds most relevant chunks for user queries
7. **Generation**: Uses Ollama LLM to generate answers based on retrieved content

### Recursive Scraping Features

- **Smart Link Detection**: Automatically identifies and follows documentation links
- **Pattern Matching**: Configurable URL patterns (e.g., `/docs/`, `/guide/`)
- **Depth Control**: Prevents infinite crawling with configurable depth limits
- **Content Filtering**: Skips non-content pages (images, APIs, search pages)
- **Progress Tracking**: Real-time feedback on scraping progress

## Configuration

Create a `.env` file for configuration:
```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

## Models

### Recommended Fast Models for Ollama:
- `llama3.2:3b` - Fast and efficient
- `qwen2.5:3b` - Good performance/speed balance
- `phi3:mini` - Very fast, good for simple queries

## License

MIT License 