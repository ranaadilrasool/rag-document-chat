import streamlit as st
import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai
from dotenv import load_dotenv
import hashlib
import re

# --- 1. PAGE CONFIG & CUSTOM CSS ---
st.set_page_config(page_title="AI Document Chat", page_icon="✨", layout="centered")

st.markdown("""
    <style>
        .stApp { background-color: #ffffff !important; }
        h1, h2, h3, h4, h5, h6, p, span, div, label, li { color: #1f2937 !important; }
        #MainMenu {visibility: hidden;} header {visibility: hidden;} footer {visibility: hidden;}
        html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
        
        .stChatInput { border-radius: 20px; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1); background-color: #262730 !important; border: 1px solid #e2e8f0; }
        .stChatInput textarea { color: #ffffff !important; }
        .stChatInput textarea::placeholder { color: #9ca3af !important; opacity: 1 !important; }
        
        [data-testid="stSidebar"] { background-color: #f8fafc !important; border-right: 1px solid #e2e8f0; }
        [data-testid="stChatMessage"] { border-radius: 12px; padding: 1rem; margin-bottom: 1rem; background-color: #f8fafc !important; border: 1px solid #e2e8f0; box-shadow: 0 1px 2px 0 rgb(0 0 0 / 0.05); }

        [data-testid="stFileUploadDropzone"] *, [data-testid="stFileUploaderDropzone"] * { color: #ffffff !important; fill: #ffffff !important; }
        .stButton > button, .stButton > button * { color: #ffffff !important; }
        [data-testid="stNotification"] *, [data-testid="stAlert"] *, [data-testid="stAlert"] p, [data-testid="stAlert"] span { color: #ffffff !important; }
        [data-testid="stException"] *, .stException * { color: #ffffff !important; }
    </style>
""", unsafe_allow_html=True)

# --- 2. SETUP ---
load_dotenv()
if "GEMINI_API_KEY" in st.secrets:
    api_key = st.secrets["GEMINI_API_KEY"]
else:
    api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("API Key not found. Please set GEMINI_API_KEY in your .env file or Streamlit secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

# --- 3. UI LAYOUT ---
st.title("✨ AI Document Assistant")
st.caption("Upload a PDF and ask questions based on its contents.")

with st.sidebar:
    st.header("📂 Document Upload")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- 4. PROCESS DOCUMENT ---
if uploaded_file is not None:
    reader = PdfReader(uploaded_file)
    
    # Extract text page by page
    full_text = ""
    for page in reader.pages:
        if page.extract_text():
            full_text += page.extract_text() + "\n"
            
    doc_hash = hashlib.md5(full_text.encode()).hexdigest()
    
    if "current_doc" not in st.session_state or st.session_state.current_doc != doc_hash:
        with st.spinner("🧠 Analyzing document..."):
            # UPGRADED CHUNKING: Split by paragraphs instead of blindly chopping words
            # This keeps sections together and looks much cleaner
            raw_paragraphs = re.split(r'\n\s*\n', full_text)
            chunks = []
            current_chunk = ""
            
            for para in raw_paragraphs:
                # If adding this paragraph makes the chunk too big, save it and start a new one
                if len(current_chunk) + len(para) > 1000: 
                    if current_chunk.strip():
                        chunks.append(current_chunk.strip())
                    current_chunk = para
                else:
                    current_chunk += "\n" + para
            
            # Don't forget the last chunk
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            
            # Fallback just in case the PDF has no paragraph breaks
            if len(chunks) == 0:
                words = full_text.split()
                chunks = [" ".join(words[i:i + 150]) for i in range(0, len(words), 150)]
            
            model = load_model()
            embeddings = model.encode(chunks)
            
            chroma_client = chromadb.Client()
            try:
                chroma_client.delete_collection(name=f"doc_{doc_hash}")
            except Exception:
                pass 
                
            collection = chroma_client.create_collection(name=f"doc_{doc_hash}")
            ids = [f"chunk_{i}" for i in range(len(chunks))]
            collection.add(documents=chunks, embeddings=embeddings.tolist(), ids=ids)
            
            st.session_state.collection = collection
            st.session_state.model = model
            st.session_state.current_doc = doc_hash
            st.session_state.messages = []
            st.success("Document ready!")

    # --- 5. CHAT LOGIC ---
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar="👤" if message["role"] == "user" else "🤖"):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask anything about this document..."):
        
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):
                question_embedding = st.session_state.model.encode(prompt).tolist()
                # We only need to pull 1 or 2 chunks now since they are larger paragraphs
                results = st.session_state.collection.query(query_embeddings=[question_embedding], n_results=2)
                
                # Format the chunks nicely
                sources = results['documents'][0]
                context = "\n\n---\n\n".join(sources)
                
                rag_prompt = f"""
                You are a helpful assistant. Answer the user's question using ONLY the context provided below. 
                If the answer is not in the context, say "I don't know based on the provided document."
                Format your answer beautifully with markdown if needed.
                
                Context:
                {context}
                
                User Question: {prompt}
                """
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=rag_prompt
                )
                answer = response.text.strip()
                
                st.markdown(answer)
                
                # CLEANED UP SOURCE CHUNKS DISPLAY
                with st.expander("🔍 View Source Context"):
                    for i, source in enumerate(sources):
                        st.markdown(f"**Source {i+1}:**")
                        st.info(source)

        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    st.info("👈 Please upload a PDF in the sidebar to get started.")