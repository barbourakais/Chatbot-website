# 🚀 Quick Start Guide

Get your Website Q&A Bot running in minutes!

## Prerequisites

1. **Python 3.8+** installed
2. **Ollama** installed and running
3. **A fast model** pulled in Ollama

## Step 1: Install Ollama

Download and install Ollama from [ollama.ai](https://ollama.ai)

```bash
# Start Ollama
ollama serve

# Pull a fast model (in a new terminal)
ollama pull llama3.2:3b
```

## Step 2: Setup the Project

```bash
# Clone or download the project
cd RAG

# Run the setup script
python setup.py

# Or install dependencies manually
pip install -r requirements.txt
```

## Step 3: Test Your Setup

```bash
# Run the test script
python test_system.py
```

## Step 4: Start Using the Bot

### Option A: Command Line Interface

```bash
# Scrape and index a website
python main.py --url "https://example.com" --scrape

# Ask questions about the scraped content
python main.py --query "What is this website about?" --domain example_com
```

### Option B: Web Interface

```bash
# Start the Streamlit web app
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

## Example Workflow

1. **Scrape a website:**
   ```bash
   python main.py --url "https://python.org" --scrape
   ```

2. **Ask questions:**
   ```bash
   python main.py --query "What is Python?" --domain python_org
   ```

3. **Get system info:**
   ```bash
   python main.py --info
   ```

## Troubleshooting

### Ollama Issues
- Make sure Ollama is running: `ollama serve`
- Check available models: `ollama list`
- Pull a model: `ollama pull llama3.2:3b`

### Python Issues
- Use Python 3.8+: `python --version`
- Install dependencies: `pip install -r requirements.txt`

### Web Scraping Issues
- Some websites may block scraping
- Try different websites
- Check your internet connection

## Configuration

Create a `.env` file to customize settings:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b
EMBEDDING_MODEL=nomic-embed-text
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_RETRIEVAL_RESULTS=5
```

## Recommended Models

For best performance, use these fast models:

- `llama3.2:3b` - Fast and efficient
- `qwen2.5:3b` - Good performance/speed balance  
- `phi3:mini` - Very fast, good for simple queries

## Next Steps

- Try different websites
- Experiment with different questions
- Explore the web interface
- Check out the system info tab

Happy questioning! 🤖 