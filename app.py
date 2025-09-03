import streamlit as st
import os
import sys
import json
from typing import List, Dict, Optional
import time
from datetime import datetime
import pyttsx3
import threading
import numpy as np
import cv2
from real_wav2lip_lipsync import RealWav2LipEngine as Wav2LipEngine, RealWav2LipAvatarRenderer as Wav2LipAvatarRenderer, create_lipsync_avatar

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from scraper import scrape_website_content, scrape_documentation_site
from embeddings import process_and_store_content, EmbeddingManager
from rag_pipeline import create_rag_pipeline
from utils import extract_domain, validate_url, get_config, format_chunks_for_display

def cleanup_old_lipsync_videos(keep_count=3):
    """Clean up old lip-sync video files, keeping only the most recent ones."""
    try:
        import glob
        import os
        
        # Find all lip-sync output files
        lipsync_files = glob.glob("lipsync_output_*.mp4")
        
        if len(lipsync_files) > keep_count:
            # Sort by modification time (newest first)
            lipsync_files.sort(key=os.path.getmtime, reverse=True)
            
            # Remove old files
            for old_file in lipsync_files[keep_count:]:
                try:
                    os.remove(old_file)
                    print(f"🗑️ Cleaned up old lip-sync video: {old_file}")
                except Exception as e:
                    print(f"⚠️ Could not remove {old_file}: {e}")
    except Exception as e:
        print(f"⚠️ Error during cleanup: {e}")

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
    
    /* Chat-specific styling */
    .chat-container {
        max-height: 600px;
        overflow-y: auto;
        padding: 1rem;
        background-color: #1a1a1a;
        border-radius: 10px;
        margin-bottom: 1rem;
        min-height: 0;
    }
    
    .chat-message {
        margin-bottom: 1rem;
        padding: 0.75rem;
        border-radius: 15px;
        max-width: 80%;
        word-wrap: break-word;
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: auto;
        text-align: right;
    }
    
    .assistant-message {
        background-color: white;
        border: 1px solid #e0e0e0;
        margin-right: auto;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #333333;
    }
    
    .chat-metadata {
        font-size: 0.8rem;
        color: #555555;
        margin-top: 0.5rem;
        padding-top: 0.5rem;
        border-top: 1px solid #eee;
        font-weight: 500;
    }
    

    
    /* Scrollbar styling for chat */
    .chat-container::-webkit-scrollbar {
        width: 6px;
    }
    
    .chat-container::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 3px;
    }
    
    .chat-container::-webkit-scrollbar-thumb {
        background: #c1c1c1;
        border-radius: 3px;
    }
    
    .chat-container::-webkit-scrollbar-thumb:hover {
        background: #a8a8a8;
    }
    
    /* Chat session button styling */
    .stButton > button {
        text-align: left !important;
        line-height: 1.3 !important;
        padding: 0.75rem 1rem !important;
        font-size: 0.9rem !important;
    }
    
    .chat-session-button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        text-align: left;
        line-height: 1.3;
        font-size: 0.9rem;
        width: 100%;
        cursor: pointer;
        transition: transform 0.2s ease;
    }
    
    .chat-session-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    .chat-session-date {
        font-size: 0.7rem;
        color: #888888;
        margin-top: 0.25rem;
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
    
    # Main content - Chat first, then other tabs
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "🌐 Scrape Website", "📊 System Info"])
    
    with tab1:
        ask_questions_tab()
    
    with tab2:
        scrape_website_tab()
    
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
    st.markdown("## 💬 Chat with Your Website")
    
    # Initialize chat sessions from persistent storage
    initialize_chat_sessions()
    
    # Get available domains
    domains = get_available_domains()
    
    if not domains:
        st.warning("⚠️ No scraped websites found. Please scrape a website first!")
        return
    
    # Create two columns: sidebar for chat sessions and main chat area
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### 📚 Chat Sessions")
        
        # New chat button
        if st.button("➕ New Chat", use_container_width=True):
            create_new_chat_session()
        
        # List existing chat sessions
        if st.session_state.chat_sessions:
            st.markdown("**Previous Chats:**")
            
            # Sort sessions by last updated (most recent first)
            sorted_sessions = sorted(
                st.session_state.chat_sessions.items(), 
                key=lambda x: x[1].get('last_updated', 0), 
                reverse=True
            )
            
            for session_id, session_data in sorted_sessions:
                session_name = session_data.get('name', f"Chat {session_id[:8]}")
                domain = session_data.get('domain', 'Unknown')
                message_count = len(session_data.get('messages', []))
                created_date = session_data.get('created_date', 'Unknown date')
                
                # Create a button for each session with better formatting
                button_text = f"💬 {session_name}\n🌐 {domain}\n\n📅 {created_date}"
                
                if st.button(button_text, 
                           key=f"session_{session_id}", 
                           use_container_width=True):
                    load_chat_session(session_id)
        else:
            st.info("No previous chats")
        
        # TTS Controls
        st.markdown("### 🔊 Text-to-Speech")
        
        # Initialize TTS settings in session state
        if 'tts_enabled' not in st.session_state:
            st.session_state.tts_enabled = True
        if 'tts_voice' not in st.session_state:
            st.session_state.tts_voice = None
        if 'tts_rate' not in st.session_state:
            st.session_state.tts_rate = 150
        if 'tts_volume' not in st.session_state:
            st.session_state.tts_volume = 0.8
        
        # Initialize lip sync components
        if 'lipsync_enabled' not in st.session_state:
            st.session_state.lipsync_enabled = True
        if 'lipsync_engine' not in st.session_state:
            # Use the specified avatar image path
            avatar_path = r"C:\Users\Kais\OneDrive\Bureau\RAG\final.png"
            print(f"🔧 Initializing lip-sync engine with avatar: {avatar_path}")
            st.session_state.lipsync_engine, st.session_state.avatar_renderer = create_lipsync_avatar(avatar_path)
            print(f"✅ Lip-sync engine initialized: {hasattr(st.session_state, 'lipsync_engine')}")
        else:
            print(f"✅ Lip-sync engine already exists: {hasattr(st.session_state, 'lipsync_engine')}")
        if 'avatar_speaking' not in st.session_state:
            st.session_state.avatar_speaking = False
        
        # Wav2Lip lip sync engine is ready to use
        
        # TTS Enable/Disable
        tts_enabled = st.checkbox("Enable TTS", value=st.session_state.tts_enabled)
        st.session_state.tts_enabled = tts_enabled
        
        if tts_enabled:
            # Voice selection
            voices = get_available_voices()
            if voices:
                voice_names = [f"{name} ({id})" for id, name in voices]
                selected_voice_idx = 0
                if st.session_state.tts_voice:
                    try:
                        selected_voice_idx = next(i for i, (id, name) in enumerate(voices) if id == st.session_state.tts_voice)
                    except StopIteration:
                        selected_voice_idx = 0
                
                selected_voice_name = st.selectbox("Voice", voice_names, index=selected_voice_idx)
                st.session_state.tts_voice = voices[voice_names.index(selected_voice_name)][0]
            
            # Speech rate
            rate = st.slider("Speech Rate", 50, 300, st.session_state.tts_rate, help="Words per minute")
            st.session_state.tts_rate = rate
            
            # Volume
            volume = st.slider("Volume", 0.0, 1.0, st.session_state.tts_volume, 0.1, help="Volume level")
            st.session_state.tts_volume = volume
            
            # Test TTS button
            if st.button("🔊 Test Voice", use_container_width=True):
                test_text = "Hello! This is a test of the text-to-speech feature."
                st.info("Testing TTS...")
                speak_text(test_text, enable_lipsync=st.session_state.lipsync_enabled, 
                          lipsync_engine=st.session_state.get('lipsync_engine'), 
                          avatar_renderer=st.session_state.get('avatar_renderer'))
        
        # Lip Sync Controls
        st.markdown("### 🎭 Avatar Lip Sync")
        
        # Lip sync enable/disable
        lipsync_enabled = st.checkbox("Enable Lip Sync", value=st.session_state.lipsync_enabled)
        st.session_state.lipsync_enabled = lipsync_enabled
        
        if lipsync_enabled:
            st.info("🎭 Avatar will lip sync with speech")
            
            # Test lip sync button
            if st.button("🎭 Test Lip Sync", use_container_width=True):
                test_text = "Hello! This is a test of the Wav2Lip lip sync animation."
                speak_text(test_text, enable_lipsync=True, 
                          lipsync_engine=st.session_state.get('lipsync_engine'), 
                          avatar_renderer=st.session_state.get('avatar_renderer'))
                st.info("🎭 Wav2Lip lip sync test started!")
                st.rerun()
            
            # Refresh avatar display button
            if st.button("🔄 Refresh Avatar", use_container_width=True):
                st.rerun()
            
            # Debug info
            if st.session_state.avatar_speaking:
                st.success("✅ Avatar is speaking")
            else:
                st.info("💤 Avatar is ready")
            
            # Avatar display
            avatar_placeholder = st.empty()
            
            if st.session_state.avatar_speaking:
                # Show processing message
                avatar_placeholder.info("🎬 Generating lip-sync video...")
            elif hasattr(st.session_state, 'current_lipsync_video') and st.session_state.current_lipsync_video:
                # Display the generated lip-sync video
                if os.path.exists(st.session_state.current_lipsync_video):
                    try:
                        with open(st.session_state.current_lipsync_video, 'rb') as video_file:
                            video_bytes = video_file.read()
                        avatar_placeholder.video(video_bytes, caption="Avatar Speaking", format="video/mp4")
                        print(f"✅ Displaying lip-sync video: {st.session_state.current_lipsync_video}")
                    except Exception as e:
                        print(f"❌ Error displaying video: {e}")
                        # Fallback to static avatar
                        avatar_frame = st.session_state.avatar_renderer.render_avatar_frame()
                        avatar_placeholder.image(avatar_frame, caption="Avatar Ready", use_column_width=True)
                else:
                    print(f"❌ Video file not found: {st.session_state.current_lipsync_video}")
                    # Fallback to static avatar
                    avatar_frame = st.session_state.avatar_renderer.render_avatar_frame()
                    avatar_placeholder.image(avatar_frame, caption="Avatar Ready", use_column_width=True)
            else:
                # Static avatar
                avatar_frame = st.session_state.avatar_renderer.render_avatar_frame()
                avatar_placeholder.image(avatar_frame, caption="Avatar Ready", use_column_width=True)
    
    with col2:
        # Domain selection
        selected_domain = st.selectbox("Select Website", domains, key="domain_selector")
        
        # Current session info and controls
        if st.session_state.current_session_id:
            current_session = st.session_state.chat_sessions.get(st.session_state.current_session_id, {})
            session_name = current_session.get('name', f"Chat {st.session_state.current_session_id[:8]}")
            
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.caption(f"📝 Current: {session_name}")
            with col2:
                if st.button("🗑️ Clear", help="Clear current chat"):
                    clear_current_chat()
            with col3:
                if st.button("💾 Save", help="Save current chat"):
                    save_current_chat()
        else:
            col1, col2 = st.columns([3, 1])
            with col2:
                if st.button("💾 Save Chat", help="Save current chat"):
                    save_current_chat()
        
        # Display chat history
        display_chat_history(selected_domain)
    
    # Question input at the bottom with better styling
    st.markdown('<div class="chat-input-container">', unsafe_allow_html=True)
    with st.form("chat_form", clear_on_submit=True):
        col1, col2 = st.columns([4, 1])
        with col1:
            question = st.text_input(
                "Ask a question...", 
                placeholder="What is this website about?", 
                key="question_input",
                help="Ask any question about the selected website"
            )
        with col2:
            submitted = st.form_submit_button("Send 💬", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    if submitted and question:
        try:
            with st.spinner("🤔 Processing your question..."):
                # Initialize embedding manager
                embedding_manager = EmbeddingManager(selected_domain)
                
                # Create RAG pipeline
                rag_pipeline = create_rag_pipeline(embedding_manager)
                
                # Get answer
                result = rag_pipeline.answer_question(question)
            
            # Add to chat history
            chat_entry = {
                'question': question,
                'answer': result['answer'],
                'confidence': result['confidence'],
                'model_used': result.get('model_used', 'Unknown'),
                'context_chunks': len(result.get('context_used', [])),
                'context_used': result.get('context_used', []),
                'timestamp': time.time()
            }
            st.session_state.chat_history.append(chat_entry)
            
            # Auto-save to current session if it exists
            if st.session_state.current_session_id:
                save_current_chat()
            
            # Rerun to show the new message
            st.rerun()
        
        except Exception as e:
            # Add error to chat history
            error_entry = {
                'question': question,
                'answer': f"❌ Error: {str(e)}",
                'confidence': 'error',
                'model_used': 'Error',
                'context_chunks': 0,
                'context_used': [],
                'timestamp': time.time()
            }
            st.session_state.chat_history.append(error_entry)
            
            # Auto-save to current session if it exists
            if st.session_state.current_session_id:
                save_current_chat()
            
            st.rerun()

def display_chat_history(selected_domain):
    """Display the chat history in a chat-like format."""
    if not st.session_state.chat_history:
        st.info("💬 Start a conversation by asking a question below!")
        return
    
    # Create a scrollable chat container only when there are messages
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    for i, entry in enumerate(st.session_state.chat_history):
        # User question
        st.markdown(f'''
        <div class="chat-message user-message">
            <strong>You:</strong><br>
            {entry['question']}
        </div>
        ''', unsafe_allow_html=True)
        
        # Bot answer with TTS button
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f'''
            <div class="chat-message assistant-message">
                <strong>🤖 Assistant:</strong><br>
                {entry['answer']}
                <div class="chat-metadata">
                    {get_confidence_emoji(entry['confidence'])} {entry['confidence'].title()} | 
                    🤖 {entry['model_used']} | 
                    📄 {entry['context_chunks']} chunks
                </div>
            </div>
            ''', unsafe_allow_html=True)
        with col2:
            if st.session_state.get('tts_enabled', False):
                if st.button("🔊", key=f"tts_{i}", help="Read this message aloud"):
                    speak_text(entry['answer'], enable_lipsync=st.session_state.get('lipsync_enabled', False),
                              lipsync_engine=st.session_state.get('lipsync_engine'), 
                              avatar_renderer=st.session_state.get('avatar_renderer'))
        
        # Show context chunks if available and confidence is not high
        if entry['context_used'] and entry['confidence'] != 'high':
            with st.expander("📄 View Sources"):
                context_text = format_chunks_for_display([chunk['content'] for chunk in entry['context_used']])
                st.markdown(context_text)
                
                # Show similarity scores
                st.markdown("### 📊 Similarity Scores")
                for j, chunk in enumerate(entry['context_used'], 1):
                    similarity = 1 - chunk['distance']  # Convert distance to similarity
                    st.progress(similarity)
                    st.caption(f"Chunk {j}: {similarity:.2%} similar")
    
    st.markdown('</div>', unsafe_allow_html=True)

def get_confidence_emoji(confidence):
    """Get emoji for confidence level."""
    confidence_emojis = {
                    'high': '🟢',
                    'medium': '🟡', 
                    'low': '🔴',
                    'error': '❌',
                    'none': '⚪'
    }
    return confidence_emojis.get(confidence, '⚪')

def initialize_tts_engine():
    """Initialize the TTS engine with settings."""
    try:
        engine = pyttsx3.init()
        
        # Get available voices
        voices = engine.getProperty('voices')
        
        # Set default voice (prefer female voice if available)
        if voices:
            for voice in voices:
                if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                    engine.setProperty('voice', voice.id)
                    break
            else:
                engine.setProperty('voice', voices[0].id)
        
        # Set speech rate (words per minute)
        engine.setProperty('rate', 150)
        
        # Set volume (0.0 to 1.0)
        engine.setProperty('volume', 0.8)
        
        return engine
    except Exception as e:
        st.error(f"Error initializing TTS engine: {e}")
        return None

def speak_text(text, engine=None, enable_lipsync=False, lipsync_engine=None, avatar_renderer=None):
    """Convert text to speech in a separate thread with optional lip sync."""
    def _speak():
        try:
            print(f"🔊 Starting TTS for: {text[:50]}...")
            
            # Initialize TTS engine
            if engine is None:
                tts_engine = initialize_tts_engine()
                if tts_engine is None:
                    print("❌ Failed to initialize TTS engine")
                    return
                print("✅ TTS engine initialized")
            else:
                tts_engine = engine
            
            # Apply user settings if available
            if hasattr(st.session_state, 'tts_voice') and st.session_state.tts_voice:
                tts_engine.setProperty('voice', st.session_state.tts_voice)
            if hasattr(st.session_state, 'tts_rate'):
                tts_engine.setProperty('rate', st.session_state.tts_rate)
            if hasattr(st.session_state, 'tts_volume'):
                tts_engine.setProperty('volume', st.session_state.tts_volume)
            
            # Clean the text for better speech
            clean_text = text.replace('*', '').replace('_', '').replace('#', '')
            
            print(f"🔍 Debug: enable_lipsync={enable_lipsync}, has_lipsync_engine={lipsync_engine is not None}")
            if enable_lipsync and lipsync_engine is not None:
                print("🎭 Starting Wav2Lip lip sync processing")
                st.session_state.avatar_speaking = True
                st.session_state.animation_start_time = time.time()
                
                # Save TTS to temporary audio file
                import tempfile
                import os
                temp_audio = tempfile.mktemp(suffix='.wav')
                
                # Create a new TTS engine for file saving
                file_tts_engine = pyttsx3.init()
                if hasattr(st.session_state, 'tts_voice') and st.session_state.tts_voice:
                    file_tts_engine.setProperty('voice', st.session_state.tts_voice)
                if hasattr(st.session_state, 'tts_rate'):
                    file_tts_engine.setProperty('rate', st.session_state.tts_rate)
                if hasattr(st.session_state, 'tts_volume'):
                    file_tts_engine.setProperty('volume', st.session_state.tts_volume)
                
                print(f"🎵 Saving TTS to: {temp_audio}")
                file_tts_engine.save_to_file(clean_text, temp_audio)
                file_tts_engine.runAndWait()
                
                # Check if audio file was created
                if os.path.exists(temp_audio) and os.path.getsize(temp_audio) > 0:
                    print(f"✅ Audio file created: {os.path.getsize(temp_audio)} bytes")
                    
                    # Start TTS audio playback immediately
                    print("🔊 Starting TTS audio playback...")
                    tts_engine.say(clean_text)
                    
                    # Start TTS completion in a separate thread so it doesn't block video generation
                    def complete_tts():
                        tts_engine.runAndWait()
                        print("✅ TTS audio completed")
                    
                    tts_thread = threading.Thread(target=complete_tts)
                    tts_thread.daemon = True
                    tts_thread.start()
                    
                    # Process with Wav2Lip in parallel
                    if avatar_renderer and avatar_renderer.avatar_image_path:
                        avatar_path = avatar_renderer.avatar_image_path
                        # Save video to project directory with timestamp
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        output_video = f"lipsync_output_{timestamp}.mp4"
                        
                        print("🎬 Generating lip-sync video in parallel...")
                        print(f"   Avatar: {avatar_path}")
                        print(f"   Audio: {temp_audio}")
                        print(f"   Output: {output_video}")
                        
                        result_video = lipsync_engine.process_audio_for_lipsync(
                            temp_audio, avatar_path, output_video
                        )
                        
                        if result_video and os.path.exists(result_video):
                            st.session_state.current_lipsync_video = result_video
                            print(f"✅ Lip-sync video generated: {result_video}")
                            print(f"   Video size: {os.path.getsize(result_video)} bytes")
                            
                            # Clean up old lip-sync videos (keep only the 3 most recent)
                            cleanup_old_lipsync_videos()
                            
                            # Force refresh the display
                            st.rerun()
                else:
                    print("❌ Avatar renderer or avatar path not found")
            else:
                print("❌ Failed to create audio file")
                print(f"   File exists: {os.path.exists(temp_audio)}")
                print(f"   File size: {os.path.getsize(temp_audio) if os.path.exists(temp_audio) else 'N/A'}")
                
                # Clean up temp audio file
                if os.path.exists(temp_audio):
                    os.remove(temp_audio)
                
                st.session_state.avatar_speaking = False
                # Regular TTS without lip sync
                print("🗣️ Speaking text (no lip-sync)...")
                print(f"🔍 Debug: enable_lipsync={enable_lipsync}, has_lipsync_engine={lipsync_engine is not None}")
                tts_engine.say(clean_text)
                tts_engine.runAndWait()
                print("✅ TTS completed")
        
        except Exception as e:
            print(f"❌ Error in text-to-speech: {e}")
            # Reset avatar state on error
            if hasattr(st.session_state, 'avatar_speaking'):
                st.session_state.avatar_speaking = False
    
    # Run TTS in a separate thread to avoid blocking the UI
    try:
        thread = threading.Thread(target=_speak)
        thread.daemon = True
        thread.start()
    except Exception as e:
        print(f"❌ Error starting TTS thread: {e}")

def get_available_voices():
    """Get list of available TTS voices."""
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty('voices')
        return [(voice.id, voice.name) for voice in voices] if voices else []
    except Exception:
        return []



def get_chat_storage_path():
    """Get the path for storing chat sessions."""
    storage_dir = "./chat_sessions"
    os.makedirs(storage_dir, exist_ok=True)
    return os.path.join(storage_dir, "chat_sessions.json")

def load_chat_sessions():
    """Load chat sessions from persistent storage."""
    storage_path = get_chat_storage_path()
    if os.path.exists(storage_path):
        try:
            with open(storage_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            st.error(f"Error loading chat sessions: {e}")
            return {}
    return {}

def save_chat_sessions(sessions):
    """Save chat sessions to persistent storage."""
    storage_path = get_chat_storage_path()
    try:
        with open(storage_path, 'w', encoding='utf-8') as f:
            json.dump(sessions, f, indent=2, ensure_ascii=False)
        return True
    except IOError as e:
        st.error(f"Error saving chat sessions: {e}")
        return False

def create_new_chat_session():
    """Create a new chat session."""
    import uuid
    session_id = str(uuid.uuid4())
    st.session_state.current_session_id = session_id
    st.session_state.chat_history = []
    st.rerun()

def load_chat_session(session_id):
    """Load an existing chat session."""
    if session_id in st.session_state.chat_sessions:
        session_data = st.session_state.chat_sessions[session_id]
        st.session_state.current_session_id = session_id
        st.session_state.chat_history = session_data.get('messages', [])
        st.rerun()

def save_current_chat():
    """Save the current chat session to both session state and persistent storage."""
    if st.session_state.current_session_id and st.session_state.chat_history:
        # Generate a name based on the first question
        first_question = st.session_state.chat_history[0]['question'] if st.session_state.chat_history else "New Chat"
        session_name = first_question[:30] + "..." if len(first_question) > 30 else first_question
        
        # Get current domain
        domains = get_available_domains()
        current_domain = domains[0] if domains else "Unknown"
        
        session_data = {
            'name': session_name,
            'domain': current_domain,
            'messages': st.session_state.chat_history.copy(),
            'created_at': time.time(),
            'last_updated': time.time(),
            'created_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Save to session state
        st.session_state.chat_sessions[st.session_state.current_session_id] = session_data
        
        # Save to persistent storage
        if save_chat_sessions(st.session_state.chat_sessions):
            st.success("💾 Chat saved!")
        else:
            st.error("❌ Failed to save chat to storage")
    else:
        st.warning("No chat to save!")

def clear_current_chat():
    """Clear the current chat session."""
    st.session_state.chat_history = []
    st.rerun()

def delete_chat_session(session_id):
    """Delete a chat session from both session state and persistent storage."""
    if session_id in st.session_state.chat_sessions:
        # Remove from session state
        del st.session_state.chat_sessions[session_id]
        
        # If this was the current session, clear it
        if st.session_state.current_session_id == session_id:
            st.session_state.current_session_id = None
            st.session_state.chat_history = []
        
        # Save to persistent storage
        save_chat_sessions(st.session_state.chat_sessions)
        st.success("🗑️ Chat session deleted!")
        st.rerun()

def initialize_chat_sessions():
    """Initialize chat sessions from persistent storage on app startup."""
    if 'chat_sessions_loaded' not in st.session_state:
        # Initialize all session state variables first
        if 'chat_sessions' not in st.session_state:
            st.session_state.chat_sessions = {}
        if 'current_session_id' not in st.session_state:
            st.session_state.current_session_id = None
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        
        # Load from persistent storage
        persistent_sessions = load_chat_sessions()
        st.session_state.chat_sessions = persistent_sessions
        st.session_state.chat_sessions_loaded = True
        
        # If no current session and we have saved sessions, load the most recent one
        if not st.session_state.current_session_id and persistent_sessions:
            # Sort by last_updated and get the most recent
            sorted_sessions = sorted(
                persistent_sessions.items(), 
                key=lambda x: x[1].get('last_updated', 0), 
                reverse=True
            )
            if sorted_sessions:
                most_recent_id = sorted_sessions[0][0]
                load_chat_session(most_recent_id)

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