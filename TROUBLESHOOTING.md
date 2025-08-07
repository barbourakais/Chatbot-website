# Troubleshooting Guide

## Dependency Installation Issues

### Problem: LangChain Dependency Conflicts

If you encounter errors like:
```
ERROR: Cannot install -r requirements.txt because these package versions have conflicting dependencies.
The conflict is caused by: langchain depends on langsmith<0.1.0 and >=0.0.77
```

### Solution Options:

#### Option 1: Use Updated Requirements (Recommended)
The `requirements.txt` file has been updated with compatible versions:
```bash
pip install -r requirements.txt
```

#### Option 2: Use Minimal Requirements
If you still have issues, use the minimal requirements file:
```bash
pip install -r requirements-minimal.txt
```

This excludes LangChain libraries and uses a fallback text chunking method.

#### Option 3: Manual Installation
Install packages individually:
```bash
pip install requests==2.31.0
pip install beautifulsoup4==4.12.2
pip install chromadb==0.4.22
pip install sentence-transformers==2.2.2
pip install nomic==2.0.8
pip install ollama==0.1.7
pip install python-dotenv==1.0.0
pip install streamlit==1.29.0
pip install tiktoken==0.5.2

# Optional LangChain (install only if needed)
pip install langchain==0.1.20
pip install langchain-community==0.0.38
pip install langchain-text-splitters==0.0.2
pip install langsmith==0.1.17
```

#### Option 4: Use Virtual Environment
Create a fresh virtual environment:
```bash
# Create virtual environment
python -m venv rag_env

# Activate (Windows)
rag_env\Scripts\activate

# Activate (macOS/Linux)
source rag_env/bin/activate

# Install requirements
pip install -r requirements.txt
```

### Other Common Issues

#### Problem: Ollama Not Found
```
Error: ollama command not found
```

**Solution:**
1. Install Ollama from [ollama.ai](https://ollama.ai)
2. Start Ollama: `ollama serve`
3. Pull a model: `ollama pull llama3.2:3b`
4. Pull the embedding model: `ollama pull nomic-embed-text`

#### Problem: Nomic Embedding Import Error
```
cannot import name 'embed' from 'nomic'
```

**Solution:**
The system will automatically fallback through multiple embedding options:
1. **Ollama nomic-embed-text** (recommended): `ollama pull nomic-embed-text`
2. **Nomic API** (requires API key)
3. **Sentence-transformers** (automatic fallback)
4. **Random embeddings** (last resort for testing)

To ensure best performance, pull the Ollama embedding model:
```bash
ollama pull nomic-embed-text
```

#### Problem: Permission Errors
```
ERROR: Permission denied
```

**Solution:**
```bash
# Use --user flag
pip install --user -r requirements.txt

# Or use virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

#### Problem: Python Version Issues
```
ERROR: This package requires Python >=3.8
```

**Solution:**
- Update to Python 3.8 or higher
- Check version: `python --version`

#### Problem: Memory Issues During Installation
```
Killed (process ran out of memory)
```

**Solution:**
```bash
# Install packages one by one
pip install --no-cache-dir -r requirements.txt

# Or install individually
pip install requests beautifulsoup4
pip install chromadb
pip install sentence-transformers
# etc.
```

### Testing Your Installation

After installation, test your setup:
```bash
python test_system.py
```

This will verify all components work correctly.

### Getting Help

If you continue having issues:

1. **Check Python version**: `python --version` (needs 3.8+)
2. **Check pip version**: `pip --version`
3. **Try minimal install**: `pip install -r requirements-minimal.txt`
4. **Use virtual environment**: Always recommended for Python projects
5. **Check system requirements**: Ensure you have enough RAM (4GB+ recommended)

### Platform-Specific Notes

#### Windows
- Use `python` instead of `python3`
- Use `pip` instead of `pip3`
- Consider using Anaconda for easier package management

#### macOS
- May need to use `python3` and `pip3`
- Install Xcode command line tools if needed: `xcode-select --install`

#### Linux
- May need to install Python dev packages: `sudo apt-get install python3-dev`
- For Ubuntu/Debian: `sudo apt-get install build-essential`

### Last Resort: Docker Installation

If all else fails, you can run the system in Docker:

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements-minimal.txt .
RUN pip install -r requirements-minimal.txt

COPY . .
CMD ["streamlit", "run", "app.py"]
```

```bash
docker build -t rag-bot .
docker run -p 8501:8501 rag-bot
```