
import json
import math
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "handbook_chunks.json"
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "retrieval_ground_truth.json"
CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"

TOP_K = 3
RRF_CONSTANT = 60


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

with open(QUESTIONS_PATH, "r", encoding="utf-8-sig") as file:
    questions = json.load(file)

documents = [chunk["text"] for chunk in chunks]
chunk_ids = [chunk["id"] for chunk in chunks]

valid_chunk_ids = set(chunk_ids)

for item in questions:
    unknown_ids = set(item["relevant_chunk_ids"]) - valid_chunk_ids

    if unknown_ids:
        raise ValueError(
            f"Unknown chunk IDs in question: {unknown_ids}"
        )

print("Loading retrieval evaluation system...")

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name="employee_handbook"
)

# Verify ChromaDB and chunk file are synchronized.
stored_ids = set(collection.get()["ids"])

if stored_ids != valid_chunk_ids:
    raise ValueError(
        "ChromaDB IDs do not match handbook_chunks.json. "
        "Rebuild the vector store before evaluating."
    )


# --------------------------------------------------
# BM25 TOKENIZATION
# --------------------------------------------------

STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "in",
    "to", "for", "and", "or", "do", "does", "how",
    "can", "i", "my", "company", "policy"
}


def tokenize(text):
    text = text.lower()

    text = re.sub(
        r"\bmfa\b",
        "multi factor authentication",
        text
    )

    words = re.findall(r"\b\w+\b", text)

    return [
        word for word in words
        if word not in STOPWORDS
    ]


tokenized_documents = [
    tokenize(document)
    for document in documents
]

bm25 = BM25Okapi(tokenized_documents)


# --------------------------------------------------
# RETRIEVAL METHODS
# --------------------------------------------------

def semantic_search(question):

    embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=len(chunks)
    )

    return results["ids"][0]


def bm25_search(question):

    scores = bm25.get_scores(tokenize(question))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    return [
        chunk_ids[index]
        for index in ranked_indices
    ]


def hybrid_search(question):

    semantic_ids = semantic_search(question)
    keyword_ids = bm25_search(question)

    rrf_scores = {}

    for rank, chunk_id in enumerate(keyword_ids, start=1):
        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (RRF_CONSTANT + rank)
        )

    for rank, chunk_id in enumerate(semantic_ids, start=1):
        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (RRF_CONSTANT + rank)
        )

    ranked_ids = sorted(
        rrf_scores,
        key=lambda chunk_id: rrf_scores[chunk_id],
        reverse=True
    )

    return ranked_ids


# --------------------------------------------------
# METRIC CALCULATIONS
# --------------------------------------------------

def precision_at_k(retrieved_ids, relevant_ids, k):

    top_results = retrieved_ids[:k]

    relevant_count = sum(
        chunk_id in relevant_ids
        for chunk_id in top_results
    )

    return relevant_count / k


def recall_at_k(retrieved_ids, relevant_ids, k):

    if not relevant_ids:
        return 0.0

    top_results = retrieved_ids[:k]

    relevant_count = sum(
        chunk_id in relevant_ids
        for chunk_id in top_results
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids, k):

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):

        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


def ndcg_at_k(retrieved_ids, relevant_ids, k):

    dcg = 0.0

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):

        if chunk_id in relevant_ids:
            dcg += 1 / math.log2(rank + 1)

    ideal_relevant_count = min(len(relevant_ids), k)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


# --------------------------------------------------
# EVALUATE EACH RETRIEVAL METHOD
# --------------------------------------------------

retrievers = {
    "Semantic-only": semantic_search,
    "BM25-only": bm25_search,
    "Hybrid RRF": hybrid_search
}

results = {}

answerable_questions = [
    item for item in questions
    if item["should_retrieve"]
]

print("\nSTARTING CHUNK-LEVEL RETRIEVAL EVALUATION")
print("=" * 65)

for retriever_name, search_function in retrievers.items():

    precision_scores = []
    recall_scores = []
    reciprocal_rank_scores = []
    ndcg_scores = []

    print(f"\nEvaluating: {retriever_name}")
    print("-" * 65)

    for item in answerable_questions:

        question = item["question"]
        relevant_ids = set(item["relevant_chunk_ids"])

        retrieved_ids = search_function(question)

        precision = precision_at_k(
            retrieved_ids, relevant_ids, TOP_K
        )

        recall = recall_at_k(
            retrieved_ids, relevant_ids, TOP_K
        )
        mrr = reciprocal_rank(
            retrieved_ids, relevant_ids, TOP_K
        )

        ndcg = ndcg_at_k(
            retrieved_ids, relevant_ids, TOP_K
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        reciprocal_rank_scores.append(mrr)
        ndcg_scores.append(ndcg)

        print(f"\nQuestion: {question}")
        print(f"Relevant chunks: {sorted(relevant_ids)}")
        print(f"Retrieved top {TOP_K}: {retrieved_ids[:TOP_K]}")
        print(f"Precision@{TOP_K}: {precision:.4f}")
        print(f"Recall@{TOP_K}: {recall:.4f}")
        print(f"Reciprocal Rank: {mrr:.4f}")
        print(f"nDCG@{TOP_K}: {ndcg:.4f}")

    results[retriever_name] = {
        "precision_at_3": sum(precision_scores) / len(precision_scores),
        "recall_at_3": sum(recall_scores) / len(recall_scores),
        "mrr": sum(reciprocal_rank_scores) / len(reciprocal_rank_scores),
        "ndcg_at_3": sum(ndcg_scores) / len(ndcg_scores)
    }


# --------------------------------------------------
# FINAL COMPARISON
# --------------------------------------------------

print("\n\nFINAL RETRIEVAL COMPARISON")
print("=" * 75)

print(
    f"{'Method':<18}"
    f"{'Precision@3':<16}"
    f"{'Recall@3':<14}"
    f"{'MRR':<12}"
    f"{'nDCG@3':<12}"
)

print("-" * 75)

for method, metrics in results.items():

    print(
        f"{method:<18}"
        f"{metrics['precision_at_3']:<16.4f}"
        f"{metrics['recall_at_3']:<14.4f}"
        f"{metrics['mrr']:<12.4f}"
        f"{metrics['ndcg_at_3']:<12.4f}"
    )

print("\nEvaluation completed.")
