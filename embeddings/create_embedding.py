import os
import hashlib

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ==========================================
# Configuration
# ==========================================

KNOWLEDGE_BASE = "data/knowledge_base"
VECTOR_DB = "vector_db"

COLLECTION_NAME = "agricultural_knowledge"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# ==========================================
# Load Embedding Model
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")


# ==========================================
# Connect to ChromaDB
# ==========================================

client = chromadb.PersistentClient(
    path=VECTOR_DB
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# ==========================================
# Extract PDF Text
# ==========================================

def extract_pdf_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# ==========================================
# Split Text
# ==========================================

def split_text(text):

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# ==========================================
# Generate Unique ID
# ==========================================

def generate_id(file_path, chunk_number):

    unique_string = f"{file_path}_{chunk_number}"

    return hashlib.md5(
        unique_string.encode()
    ).hexdigest()


# ==========================================
# Process PDFs
# ==========================================

new_chunks = []
new_metadata = []
new_ids = []


for root, dirs, files in os.walk(KNOWLEDGE_BASE):

    for file in files:

        if not file.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(root, file)

        print(f"\nChecking: {pdf_path}")

        # Extract text
        text = extract_pdf_text(pdf_path)

        if not text.strip():

            print("No text found. Skipping.")

            continue

        # Split
        chunks = split_text(text)

        print(f"Chunks found: {len(chunks)}")


        for chunk_number, chunk in enumerate(chunks):

            chunk_id = generate_id(
                pdf_path,
                chunk_number
            )

            # Check whether chunk already exists
            existing = collection.get(
                ids=[chunk_id]
            )

            if existing["ids"]:

                continue

            # New chunk
            new_chunks.append(chunk)

            new_metadata.append({

                "source": file,

                "path": pdf_path,

                "chunk": chunk_number

            })

            new_ids.append(chunk_id)


# ==========================================
# Add New Data
# ==========================================

if not new_chunks:

    print("\nNo new documents/chunks found.")

else:

    print(
        f"\nNew chunks to add: {len(new_chunks)}"
    )

    print("\nGenerating embeddings...")

    embeddings = embedding_model.encode(
        new_chunks,
        show_progress_bar=True
    )

    print("Adding to ChromaDB...")

    collection.add(

        ids=new_ids,

        documents=new_chunks,

        embeddings=embeddings.tolist(),

        metadatas=new_metadata

    )

    print("\nNew knowledge successfully added!")


# ==========================================
# Database Statistics
# ==========================================

print("\n================================")
print("Vector Database Status")
print("================================")

print(
    f"Total stored chunks: {collection.count()}"
)

print(
    f"Database location: {VECTOR_DB}"
)