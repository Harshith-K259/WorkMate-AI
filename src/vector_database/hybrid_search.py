
import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# 1. Find the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "handbook_chunks.json"
)

# 2. Load handbook chunks
with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

documents = [chunk["text"] for chunk in chunks]
chunk_ids = [chunk["id"] for chunk in chunks]


# 3. Prepare BM25 keyword search
STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "in",
    "to", "for", "and", "or", "do", "does", "how",
    "can", "i", "my", "company", "policy"
}


def tokenize(text):
    text = text.lower()

    # Expand common abbreviation
    text = re.sub(
        r"\bmfa\b",
        "multi factor authentication",
        text
    )

    words = re.findall(r"\b\w+\b", text)

    words = [
        word for word in words
        if word not in STOPWORDS
    ]

    return words


tokenized_documents = [
    tokenize(document) for document in documents
]

bm25 = BM25Okapi(tokenized_documents)


# 4. Load semantic search model and ChromaDB
model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(
    path=str(PROJECT_ROOT / "data" / "chroma_db")
)

collection = client.get_collection(
    name="employee_handbook"
)


# 5. Ask the user a question
query = input("Enter your hybrid search question: ")

# Store combined rankings here
rrf_scores = {}


# 6. Get BM25 rankings
tokenized_query = tokenize(query)

bm25_scores = bm25.get_scores(tokenized_query)

bm25_ranked_indices = bm25_scores.argsort()[::-1][:5]

for rank, index in enumerate(bm25_ranked_indices, start=1):
    chunk_id = chunk_ids[index]

    # Reciprocal Rank Fusion score
    score = 1 / (60 + rank)

    rrf_scores[chunk_id] = (
        rrf_scores.get(chunk_id, 0) + score
    )


# 7. Get semantic search rankings
query_embedding = model.encode(query).tolist()

semantic_results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)
# 7. Check whether the search results are relevant

SEMANTIC_DISTANCE_THRESHOLD = 1.5

best_bm25_score = max(bm25_scores)

semantic_distances = semantic_results["distances"][0]
best_semantic_distance = min(semantic_distances)

print("\nRetrieval Quality Check:")
print(f"Best BM25 score: {best_bm25_score:.4f}")
print(f"Best semantic distance: {best_semantic_distance:.4f}")

# Reject only when both retrievers lack sufficient evidence
if (
    best_bm25_score <= 0
    and best_semantic_distance >= SEMANTIC_DISTANCE_THRESHOLD
):
    print("\nI couldn't find relevant information in the handbook.")
    raise SystemExit

semantic_ids = semantic_results["ids"][0]

for rank, chunk_id in enumerate(semantic_ids, start=1):
    score = 1 / (60 + rank)

    rrf_scores[chunk_id] = (
        rrf_scores.get(chunk_id, 0) + score
    )


# 8. Sort chunks using combined RRF scores
ranked_chunks = sorted(
    rrf_scores.items(),
    key=lambda item: item[1],
    reverse=True
)


# 9. Display hybrid search results
print("\nHybrid Search Results:\n")

for chunk_id, score in ranked_chunks[:3]:

    chunk = next(
        chunk for chunk in chunks
        if chunk["id"] == chunk_id
    )

    print(f"Chunk ID: {chunk_id}")
    print(f"Page: {chunk['page']}")
    print(f"RRF Score: {score:.6f}")
    print(f"Content: {chunk['text']}")
    print("-" * 80)
