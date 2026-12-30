
import json
import numpy as np
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parents[2]

CHUNKS_FILE = BASE_DIR / "data" / "processed" / "handbook_chunks.json"
EMBEDDINGS_FILE = BASE_DIR / "data" / "processed" / "handbook_embeddings.npy"
DB_PATH = BASE_DIR / "data" / "chroma_db"

# Load chunks
with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Load embeddings
embeddings = np.load(EMBEDDINGS_FILE)

# Connect to ChromaDB
client = chromadb.PersistentClient(path=str(DB_PATH))

# Delete old collection if it exists
try:
    client.delete_collection(name="employee_handbook")
    print("Old collection deleted.")
except Exception:
    print("No old collection found.")

# Create a fresh collection
collection = client.create_collection(
    name="employee_handbook"
)

# Store chunks and embeddings
collection.add(
    ids=[chunk["id"] for chunk in chunks],
    documents=[chunk["text"] for chunk in chunks],
    embeddings=embeddings.tolist(),
    metadatas=[{"page": chunk["page"]} for chunk in chunks]
)

print("\nNew chunks stored successfully!")
print("Total records:", collection.count())
