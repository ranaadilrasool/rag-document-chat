import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

pdf_path = "data/sample.pdf"

# 1. Read the PDF (same as before)
if not os.path.exists(pdf_path):
    print(f"❌ Error: Could not find {pdf_path}.")
else:
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        if page.extract_text():
            full_text += page.extract_text() + "\n"

    # 2. Chunk the text (same as before)
    def split_into_chunks(text, chunk_size=100):
        words = text.split()
        return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

    chunks = split_into_chunks(full_text, chunk_size=100)
    print(f"✅ Created {len(chunks)} chunks.")

    # 3. LOAD THE EMBEDDING MODEL
    print("⏳ Loading the embedding model (this might take 10-20 seconds the very first time)...")
    # all-MiniLM-L6-v2 is a small, fast, and free model that runs locally on your PC
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✅ Model loaded!")

    # 4. CREATE EMBEDDINGS FOR EVERY CHUNK
    print("🧠 Converting chunks to numbers (embeddings)...")
    # This line does all the heavy lifting. It passes our list of text chunks to the model.
    embeddings = model.encode(chunks)

    # 5. PROVE IT WORKED
    print("\n--- SUCCESS ---")
    print(f"We have {len(chunks)} chunks.")
    print(f"Each chunk is now represented by a list of {len(embeddings[0])} numbers.")
    
    print("\nHere are the first 5 numbers of the embedding for Chunk 1:")
    print(embeddings[0][:5])