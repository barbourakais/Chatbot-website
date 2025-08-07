#!/usr/bin/env python3
"""
Setup script for Website Q&A Bot
Helps users get started quickly with the RAG system.
"""

import os
import sys
import subprocess
import platform

def print_banner():
    """Print the setup banner."""
    print("=" * 60)
    print("🌐 Website Q&A Bot Setup")
    print("=" * 60)
    print("This script will help you set up the RAG website Q&A bot.")
    print()

def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    else:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True

def install_dependencies():
    """Install Python dependencies."""
    print("\n📦 Installing Python dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing dependencies: {e}")
        return False

def check_ollama():
    """Check if Ollama is installed and running."""
    print("\n🤖 Checking Ollama installation...")
    
    # Check if ollama command exists
    try:
        result = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Ollama is installed: {result.stdout.strip()}")
        else:
            print("❌ Ollama is not installed or not in PATH")
            return False
    except FileNotFoundError:
        print("❌ Ollama is not installed")
        print("\n📥 To install Ollama:")
        print("   Visit: https://ollama.ai")
        print("   Or run: curl -fsSL https://ollama.ai/install.sh | sh")
        return False
    
    # Check if Ollama is running
    try:
        import ollama
        client = ollama.Client(host="http://localhost:11434")
        models = client.list()
        print("✅ Ollama is running")
        
        # Check for available models
        available_models = [model['name'] for model in models['models']]
        if available_models:
            print(f"📦 Available models: {', '.join(available_models)}")
        else:
            print("⚠️  No models found. You'll need to pull a model.")
        
        return True
    except Exception as e:
        print(f"❌ Ollama is not running: {e}")
        print("\n🚀 To start Ollama:")
        print("   ollama serve")
        return False

def suggest_models():
    """Suggest models to pull."""
    print("\n💡 Recommended models to pull:")
    print("   ollama pull llama3.2:3b    # Fast and efficient")
    print("   ollama pull qwen2.5:3b      # Good performance/speed balance")
    print("   ollama pull phi3:mini       # Very fast, good for simple queries")

def create_env_file():
    """Create a .env file if it doesn't exist."""
    print("\n⚙️  Setting up configuration...")
    
    if os.path.exists(".env"):
        print("✅ .env file already exists")
        return True
    
    try:
        with open(".env", "w") as f:
            f.write("""# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b

# Embedding Configuration
EMBEDDING_MODEL=nomic-embed-text

# Text Processing Configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_RETRIEVAL_RESULTS=5
""")
        print("✅ Created .env file with default configuration")
        return True
    except Exception as e:
        print(f"❌ Error creating .env file: {e}")
        return False

def run_tests():
    """Run basic tests to verify setup."""
    print("\n🧪 Running basic tests...")
    
    try:
        # Test imports
        import requests
        import chromadb
        import streamlit
        print("✅ All required packages are available")
        
        # Test configuration
        from utils import get_config
        config = get_config()
        print("✅ Configuration loaded successfully")
        
        print("✅ Basic tests passed")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False

def show_usage_examples():
    """Show usage examples."""
    print("\n📚 Usage Examples:")
    print("\n1. Scrape and index a website:")
    print("   python main.py --url 'https://example.com' --scrape")
    
    print("\n2. Ask questions about the scraped content:")
    print("   python main.py --query 'What is this website about?' --domain example_com")
    
    print("\n3. Run the web interface:")
    print("   streamlit run app.py")
    
    print("\n4. Get system information:")
    print("   python main.py --info")

def main():
    """Main setup function."""
    print_banner()
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\n❌ Setup failed at dependency installation")
        sys.exit(1)
    
    # Check Ollama
    ollama_ok = check_ollama()
    if not ollama_ok:
        suggest_models()
    
    # Create configuration
    if not create_env_file():
        print("\n❌ Setup failed at configuration creation")
        sys.exit(1)
    
    # Run tests
    if not run_tests():
        print("\n❌ Setup failed at testing")
        sys.exit(1)
    
    # Show usage
    show_usage_examples()
    
    print("\n" + "=" * 60)
    if ollama_ok:
        print("🎉 Setup completed successfully!")
        print("You can now start using the Website Q&A Bot.")
    else:
        print("⚠️  Setup completed with warnings.")
        print("Please install and start Ollama to use the full functionality.")
    print("=" * 60)

if __name__ == "__main__":
    main() 