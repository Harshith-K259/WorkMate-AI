
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    ROOT / "evaluation"
    / "query_expansion_answerability_results.json"
)

CHUNKS_PATH = (
    ROOT / "data" / "processed"
    / "handbook_chunks.json"
)

CHROMA_PATH = ROOT / "data" / "chroma_db"

MODEL_NAME = "all-MiniLM-L6-v2"

THRESHOLD = 1.5


with open(RESULTS_PATH, encoding="utf-8") as file:
    results = json.load(file)

with open(CHUNKS_PATH, encoding="utf-8") as file:
    chunks = json.load(file)


chunk_lookup = {
    chunk["id"]: chunk
    for chunk in chunks
}


model = SentenceTransformer(MODEL_NAME)

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name="employee_handbook"
)


for condition in ["Original query", "Expanded query"]:

    print("\n" + "=" * 75)
    print(condition)
    print("=" * 75)

    for item in results["details"][condition]:

        if item["should_retrieve"]:
            continue

        if not item["accepted"]:
            continue

        query = item["search_query"]

        embedding = model.encode([query]).tolist()

        retrieved = collection.query(
            query_embeddings=embedding,
            n_results=12
        )

        ids = retrieved["ids"][0]
        distances = retrieved["distances"][0]

        print("\nQUESTION:", item["question"])
        print("SEARCH QUERY:", query)

        print("\nBEST MATCHES:")

        for chunk_id, distance in zip(ids[:3], distances[:3]):

            chunk = chunk_lookup[chunk_id]

            print(
                f"\n{chunk_id} | Distance: {distance:.4f}"
            )

            print("Page:", chunk["page"])
            print("Text:", chunk["text"])

        print("\n" + "-" * 75)
