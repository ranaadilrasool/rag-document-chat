import os
import sys
from dotenv import load_dotenv

# --- 1. Load the API key from the .env file ---
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ GEMINI_API_KEY not found in .env")
    sys.exit(1)
print(f"✅ API key loaded (ends in ...{api_key[-4:]})")

# --- 2. Import every library, print its version ---
import streamlit
print(f"✅ streamlit             {streamlit.__version__}")

import pypdf
print(f"✅ pypdf                 {pypdf.__version__}")

import sentence_transformers
print(f"✅ sentence-transformers {sentence_transformers.__version__}")

import chromadb
print(f"✅ chromadb              {chromadb.__version__}")

import google.genai
print(f"✅ google-genai          OK")

# --- 3. Live API call to test the connection ---
from google import genai

print("\n⏳ Testing live Gemini call...")
client = genai.Client(api_key=api_key)

# Updated to the available 3.5 Flash-Lite model
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Reply with exactly: READY"
)

print(f"✅ Gemini responded: {response.text.strip()}")
print("\n🎉 Environment is fully working. Report back and we move to Step 2.")