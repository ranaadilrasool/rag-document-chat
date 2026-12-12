import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai
from dotenv import load_dotenv

# 1. Load API Key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

pdf_path = "data/sample.pdf"

if not os.path.exists(pdf_path):
    print(f"❌ Error: Could not find {pdf_path}.")
else:
    # 2. Read and Chunk
    reader = PdfReader(pdf_path)
    full_text = "".join([page.extract_text() + "\n" for page in reader.pages if page.extract_text()])
    words = full_text.split()
    chunks = [" ".join(words[i:i + 100]) for i in range(0, len(words), 100)]

    # 3. Create Embeddings and Store in ChromaDB
    print("🧠 Loading model and saving to database...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="acme_handbook")
    
    embeddings = model.encode(chunks)
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, embeddings=embeddings.tolist(), ids=ids)

    # 4. Ask a Question
    question = "What is the maximum reimbursement for home office equipment, and how long do we have to submit expenses?"
    print(f"\n❓ User Question: {question}")

    # 5. Find the top 2 relevant chunks
    question_embedding = model.encode(question).tolist()
    results = collection.query(query_embeddings=[question_embedding], n_results=2)
    
    # Combine the 2 found chunks into one block of text
    retrieved_context = "\n\n".join(results['documents'][0])
    
    print("\n🔍 Found relevant context from the PDF:")
    print(f"---\n{retrieved_context}\n---")

    # 6. Send to Gemini
    print("\n⏳ Asking Gemini to generate the answer...")
    
    prompt = f"""
    You are a helpful assistant. Answer the user's question using ONLY the context provided below. 
    If the answer is not in the context, say "I don't know."
    
    Context:
    {retrieved_context}
    
    User Question: {question}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    print("\n🤖 GEMINI'S FINAL ANSWER:")
    print("=" * 50)
    print(response.text.strip())
    print("=" * 50)