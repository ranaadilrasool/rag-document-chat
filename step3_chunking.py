import os
from pypdf import PdfReader

pdf_path = "data/sample.pdf"

if not os.path.exists(pdf_path):
    print(f"❌ Error: Could not find {pdf_path}.")
else:
    print(f"📄 Reading {pdf_path}...")
    reader = PdfReader(pdf_path)
    
    # 1. Extract text from ALL pages and combine them
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
            
    print(f"✅ Total characters extracted: {len(full_text)}")

    # 2. THE CHUNKING LOGIC
    # We will split the text into chunks of 100 words each.
    # We use words instead of characters so we don't chop words in half.
    def split_into_chunks(text, chunk_size=100):
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            # Join the words back together with spaces
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
        return chunks

    chunks = split_into_chunks(full_text, chunk_size=100)

    print(f"✅ Successfully split the document into {len(chunks)} chunks.\n")

    # 3. Print the first 2 chunks so we can see what they look like
    for i in range(min(2, len(chunks))):
        print(f"--- CHUNK {i+1} ---")
        print(chunks[i])
        print("-" * 30)