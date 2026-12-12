import os
from pypdf import PdfReader

# 1. Define where the file is
pdf_path = "data/sample.pdf"

# 2. Check if the file actually exists so the program doesn't crash
if not os.path.exists(pdf_path):
    print(f"❌ Error: Could not find {pdf_path}.")
    print("Please make sure you put a PDF named 'sample.pdf' inside the 'data' folder.")
else:
    print(f"📄 Opening {pdf_path}...\n")
    
    # 3. Load the PDF
    reader = PdfReader(pdf_path)
    print(f"✅ Total pages found: {len(reader.pages)}")
    
    # 4. Grab the first page
    first_page = reader.pages[0]
    
    # 5. Extract the raw text
    raw_text = first_page.extract_text()
    
    # 6. Show the user what the AI "sees"
    print("\n--- HERE IS EXACTLY WHAT THE CODE SEES (FIRST 500 CHARS) ---")
    print(raw_text[:500])
    print("\n------------------------------------------------------------")