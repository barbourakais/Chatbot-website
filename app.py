import streamlit as st
import os
import sys
from typing import List, Dict, Optional
import time

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from scraper import scrape_website_content, scrape_documentation_site
from embeddings import process_and_store_content, EmbeddingManager
from rag_pipeline import create_rag_pipeline
from utils import extract_domain, validate_url, get_config, format_chunks_for_display

# Page configuration
st.set_page_config(
    page_title="Website Q&A Bot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #764ba2 0%, #667eea 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🌐 Website Q&A Bot</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Ask questions about any website using RAG and local LLMs</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # System info
        config = get_config()
        st.info(f"**LLM Model:** {config['ollama_model']}")
        st.info(f"**Embedding Model:** {config['embedding_model']}")
        
        # Available domains
        st.markdown("## 📁 Available Domains")
        domains = get_available_domains()
        if domains:
            for domain in domains:
                st.write(f"• {domain}")
        else:
            st.warning("No domains found. Scrape a website first!")
        
        # System status
        st.markdown("## 🔧 System Status")
        if check_ollama_connection():
            st.success("✅ Ollama Connected")
        else:
            st.error("❌ Ollama Not Connected")
            st.info("Please start Ollama and pull a model")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🌐 Scrape Website", "🤔 Ask Questions", "📊 System Info"])
    
    with tab1:
        scrape_website_tab()
    
    with tab2:
        ask_questions_tab()
    
    with tab3:
        system_info_tab()

def scrape_website_tab():
    """Tab for scraping and indexing websites."""
    st.markdown("## 🌐 Scrape and Index Website")
    
    with st.form("scrape_form"):
        url = st.text_input("Website URL", placeholder="https://nextjs.org/docs")
        
        col1, col2 = st.columns(2)
        with col1:
            max_pages = st.slider("Maximum pages to scrape", 1, 100, 20)
        with col2:
            max_depth = st.slider("Maximum link depth", 1, 5, 3)
        
        # Advanced options
        with st.expander("🔧 Advanced Scraping Options"):
            recursive = st.checkbox("Use recursive scraping (recommended for docs)", value=True)
            
            doc_patterns_text = st.text_input(
                "URL patterns to follow (comma-separated)", 
                placeholder="/docs/, /guide/, /api/",
                help="Leave empty to auto-detect patterns from URL"
            )
            
            if doc_patterns_text:
                doc_patterns = [pattern.strip() for pattern in doc_patterns_text.split(",")]
            else:
                doc_patterns = None
        
        col1, col2 = st.columns(2)
        with col1:
            submitted = st.form_submit_button("🚀 Scrape & Index", use_container_width=True)
        with col2:
            clear_data = st.form_submit_button("🗑️ Clear All Data", use_container_width=True)
    
    if submitted and url:
        if not validate_url(url):
            st.error("❌ Invalid URL format. Please enter a valid URL.")
            return
        
        try:
            scraping_type = "recursive" if recursive else "standard"
            with st.spinner(f"🌐 Scraping website using {scraping_type} mode... this may take a while due to the depth of the website"):
                # Scrape website
                if recursive:
                    content = scrape_documentation_site(url, doc_patterns, max_pages, max_depth)
                else:
                    content = scrape_website_content(url, max_pages)
                
                if not content.strip():
                    st.error("❌ No content found on the website")
                    return
                
                # Extract domain
                domain = extract_domain(url)
                
                # Process and store content
                with st.spinner("🔧 Processing and storing content..."):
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
                
                # Show results
                info = embedding_manager.get_collection_info()
                st.success(f"✅ Successfully scraped and indexed website!")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Pages Scraped", max_pages)
                with col2:
                    st.metric("Content Length", f"{len(content):,} chars")
                with col3:
                    st.metric("Chunks Created", info['chunk_count'])
                with col4:
                    st.metric("Scraping Mode", scraping_type.title())
                
                if recursive:
                    st.info(f"🔄 Used recursive scraping with depth {max_depth}")
                    if doc_patterns:
                        st.info(f"📋 Followed URL patterns: {', '.join(doc_patterns)}")
                
                st.info(f"💡 You can now ask questions about this website in the 'Ask Questions' tab!")
                
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
    
    elif clear_data:
        if st.button("🗑️ Confirm Clear All Data"):
            clear_all_data()
            st.success("✅ All data cleared!")

def ask_questions_tab():
    """Tab for asking questions about scraped content."""
    st.markdown("## 🤔 Ask Questions")
    
    # Get available domains
    domains = get_available_domains()
    
    if not domains:
        st.warning("⚠️ No scraped websites found. Please scrape a website first!")
        return
    
    # Domain selection
    selected_domain = st.selectbox("Select Website", domains)
    
    # Question input
    question = st.text_input("Your Question", placeholder="What is this website about?")
    
    if st.button("🤖 Get Answer", disabled=not question):
        if not question:
            st.warning("Please enter a question")
            return
        
        try:
            with st.spinner("🤔 Processing your question..."):
                # Initialize embedding manager
                embedding_manager = EmbeddingManager(selected_domain)
                
                # Create RAG pipeline
                rag_pipeline = create_rag_pipeline(embedding_manager)
                
                # Get answer
                result = rag_pipeline.answer_question(question)
            
            # Display answer
            st.markdown("### 🤖 Answer")
            st.write(result['answer'])
            
            # Display metadata
            col1, col2, col3 = st.columns(3)
            with col1:
                confidence_color = {
                    'high': '🟢',
                    'medium': '🟡', 
                    'low': '🔴',
                    'error': '❌',
                    'none': '⚪'
                }.get(result['confidence'], '⚪')
                st.metric("Confidence", f"{confidence_color} {result['confidence'].title()}")
            
            with col2:
                st.metric("Model Used", result.get('model_used', 'Unknown'))
            
            with col3:
                context_count = len(result.get('context_used', []))
                st.metric("Context Chunks", context_count)
            
            # Show context chunks if available
            if result.get('context_used'):
                with st.expander("📄 View Context Chunks Used"):
                    context_text = format_chunks_for_display([chunk['content'] for chunk in result['context_used']])
                    st.markdown(context_text)
                    
                    # Show similarity scores
                    st.markdown("### 📊 Similarity Scores")
                    for i, chunk in enumerate(result['context_used'], 1):
                        similarity = 1 - chunk['distance']  # Convert distance to similarity
                        st.progress(similarity)
                        st.caption(f"Chunk {i}: {similarity:.2%} similar")
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

def system_info_tab():
    """Tab for displaying system information."""
    st.markdown("## 📊 System Information")
    
    config = get_config()
    
    # Configuration
    st.markdown("### ⚙️ Configuration")
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Ollama URL", config['ollama_base_url'])
        st.metric("LLM Model", config['ollama_model'])
        st.metric("Embedding Model", config['embedding_model'])
    
    with col2:
        st.metric("Chunk Size", config['chunk_size'])
        st.metric("Chunk Overlap", config['chunk_overlap'])
        st.metric("Max Retrieval Results", config['max_retrieval_results'])
    
    # Ollama status
    st.markdown("### 🔧 Ollama Status")
    if check_ollama_connection():
        st.success("✅ Ollama is running and accessible")
        
        # Show available models
        try:
            import ollama
            client = ollama.Client(host=config['ollama_base_url'])
            models = client.list()
            
            st.markdown("#### 📦 Available Models")
            for model in models['models']:
                st.write(f"• {model['name']} ({model['size']})")
                
        except Exception as e:
            st.error(f"❌ Error getting models: {str(e)}")
    else:
        st.error("❌ Ollama is not running or not accessible")
        st.info("💡 Please start Ollama and pull a model using: `ollama pull llama3.2:3b`")
    
    # Database information
    st.markdown("### 💾 Database Information")
    domains = get_available_domains()
    if domains:
        for domain in domains:
            try:
                embedding_manager = EmbeddingManager(domain)
                info = embedding_manager.get_collection_info()
                st.write(f"**{domain}**: {info['chunk_count']} chunks")
            except Exception as e:
                st.write(f"**{domain}**: Error - {str(e)}")
    else:
        st.info("No databases found")

def get_available_domains() -> List[str]:
    """Get list of available domains from the database."""
    try:
        import os
        db_path = "./chroma_db"
        if os.path.exists(db_path):
            domains = [d for d in os.listdir(db_path) if os.path.isdir(os.path.join(db_path, d))]
            return domains
        return []
    except Exception:
        return []

def check_ollama_connection() -> bool:
    """Check if Ollama is running and accessible."""
    try:
        import ollama
        config = get_config()
        client = ollama.Client(host=config['ollama_base_url'])
        client.list()
        return True
    except Exception:
        return False

def clear_all_data():
    """Clear all data from the database."""
    try:
        import shutil
        db_path = "./chroma_db"
        if os.path.exists(db_path):
            shutil.rmtree(db_path)
            os.makedirs(db_path, exist_ok=True)
    except Exception as e:
        st.error(f"Error clearing data: {str(e)}")

if __name__ == "__main__":
    main() 