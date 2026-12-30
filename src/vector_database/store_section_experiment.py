
import json
import numpy as np
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer


# -----------------------------------------
# PATHS AND CONFIGURATION
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    BASE_DIR / "data" / "processed"
    / "handbook_chunks_section_experiment.json"
)

EMBEDDINGS_FILE = (
    BASE_DIR / "data" / "processed"
    / "handbook_section_experiment_embeddings.npy"
)

DB_PATH = BASE_DIR / "data" / "chroma_db"

EXPERIMENT_COLLECTION = "employee_handbook_section_exp_v1"

MODEL_NAME = "all-MiniLM-L6-v2"


# -----------------------------------------
# LOAD EXPERIMENTAL CHUNKS
# -----------------------------------------

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

texts = [chunk["text"] for chunk in chunks]

print("Experimental chunks loaded:", len(chunks))


# -----------------------------------------
# GENERATE EMBEDDINGS
# -----------------------------------------

print("\nLoading embedding model...")

model = SentenceTransformer(MODEL_NAME)

embeddings = model.encode(
    texts,
    convert_to_numpy=True
)

np.save(EMBEDDINGS_FILE, embeddings)

print("Embeddings generated:", embeddings.shape)
print("Embeddings saved:", EMBEDDINGS_FILE)


# -----------------------------------------
# CONNECT TO EXISTING DATABASE
# -----------------------------------------

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)


# -----------------------------------------
# REBUILD ONLY THE EXPERIMENTAL COLLECTION
# -----------------------------------------

try:
    client.delete_collection(
        name=EXPERIMENT_COLLECTION
    )
    print("\nPrevious experimental collection deleted.")

except Exception:
    print("\nNo previous experimental collection found.")


collection = client.create_collection(
    name=EXPERIMENT_COLLECTION,
    metadata={"hnsw:space": "l2"}
)


# -----------------------------------------
# STORE EXPERIMENTAL CHUNKS
# -----------------------------------------

metadatas = []

for chunk in chunks:

    metadata = {
        "page": chunk["page"],
        "section_heading": chunk["section_heading"]
    }

    if chunk["section_number"] is not None:
        metadata["section_number"] = chunk["section_number"]

    metadatas.append(metadata)


collection.add(
    ids=[chunk["id"] for chunk in chunks],
    documents=texts,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)


# -----------------------------------------
# VERIFY STORAGE
# -----------------------------------------

print("\nEXPERIMENTAL STORAGE COMPLETED")
print("=" * 50)

print("Collection:", EXPERIMENT_COLLECTION)
print("Stored records:", collection.count())
print("Embedding dimensions:", embeddings.shape[1])
print("Production collection was not modified.")
