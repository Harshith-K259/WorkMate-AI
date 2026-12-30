
import json
import math
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "handbook_chunks.json"
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "retrieval_ground_truth.json"
CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"

TOP_K = 3
CANDIDATE_K = 5
RRF_CONSTANT = 60

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

with open(CHUNKS_PATH, "r", encoding="utf-8-sig") as file:
    chunks = json.load(file)

with open(QUESTIONS_PATH, "r", encoding="utf-8-sig") as file:
    questions = json.load(file)

documents = [chunk["text"] for chunk in chunks]
chunk_ids = [chunk["id"] for chunk in chunks]

valid_chunk_ids = set(chunk_ids)

for item in questions:
    unknown_ids = set(item["relevant_chunk_ids"]) - valid_chunk_ids

    if unknown_ids:
        raise ValueError(f"Unknown chunk IDs: {unknown_ids}")

print("Loading embedding model...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading ChromaDB...")

client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = client.get_collection(name="employee_handbook")

stored_ids = set(collection.get()["ids"])

if stored_ids != valid_chunk_ids:
    raise ValueError(
        "ChromaDB IDs do not match handbook_chunks.json."
    )

print("Loading cross-encoder model...")
print("First-time download may take a few minutes.")

cross_encoder = CrossEncoder(CROSS_ENCODER_NAME)

print("All models loaded successfully.")
print("Total document chunks:", len(chunks))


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


bm25 = BM25Okapi([
    tokenize(document)
    for document in documents
])


# --------------------------------------------------
# RETRIEVAL METHODS
# --------------------------------------------------

def semantic_search(question):

    embedding = embedding_model.encode(question).tolist()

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

    return sorted(
        rrf_scores,
        key=lambda chunk_id: rrf_scores[chunk_id],
        reverse=True
    )


# --------------------------------------------------
# CROSS-ENCODER RERANKING
# --------------------------------------------------

chunk_lookup = {
    chunk["id"]: chunk["text"]
    for chunk in chunks
}


def rerank_with_cross_encoder(question, candidate_ids):

    candidate_pairs = []

    for chunk_id in candidate_ids:

        passage = chunk_lookup[chunk_id]

        candidate_pairs.append([
            question,
            passage
        ])

    scores = cross_encoder.predict(candidate_pairs)

    scored_results = list(zip(candidate_ids, scores))

    scored_results.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    ranked_ids = [
        chunk_id
        for chunk_id, score in scored_results
    ]

    return ranked_ids, scored_results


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

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):

        if chunk_id in relevant_ids:
            dcg += 1 / math.log2(rank + 1)

    ideal_count = min(len(relevant_ids), k)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

answerable_questions = [
    item for item in questions
    if item["should_retrieve"]
]

methods = [
    "Semantic-only",
    "BM25-only",
    "Hybrid RRF",
    "Hybrid + Cross-encoder"
]

results = {
    method: {
        "precision": [],
        "recall": [],
        "mrr": [],
        "ndcg": []
    }
    for method in methods
}

candidate_recall_scores = []

print("\nSTARTING CROSS-ENCODER RERANKING EVALUATION")
print("=" * 75)

for item in answerable_questions:

    question = item["question"]
    relevant_ids = set(item["relevant_chunk_ids"])

    semantic_ids = semantic_search(question)
    keyword_ids = bm25_search(question)
    hybrid_ids = hybrid_search(question)

    # Rerank only the top five hybrid candidates.
    candidate_ids = hybrid_ids[:CANDIDATE_K]

    reranked_ids, scored_results = rerank_with_cross_encoder(
        question,
        candidate_ids
    )

    # Candidate recall measures whether relevant chunks
    # were available to the cross-encoder in the first place.
    candidate_recall = recall_at_k(
        candidate_ids,
        relevant_ids,
        CANDIDATE_K
    )

    candidate_recall_scores.append(candidate_recall)

    retrieved_methods = {
        "Semantic-only": semantic_ids,
        "BM25-only": keyword_ids,
        "Hybrid RRF": hybrid_ids,
        "Hybrid + Cross-encoder": reranked_ids
    }

    print(f"\nQuestion: {question}")
    print("Relevant chunks:", sorted(relevant_ids))
    print("Hybrid candidates:", candidate_ids)
    print("Reranked top 3:", reranked_ids[:TOP_K])
    print(f"Candidate Recall@{CANDIDATE_K}: {candidate_recall:.4f}")

    print("Cross-encoder scores:")

    for chunk_id, score in scored_results:
        print(f"  {chunk_id}: {float(score):.4f}")

    for method, retrieved_ids in retrieved_methods.items():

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

        results[method]["precision"].append(precision)
        results[method]["recall"].append(recall)
        results[method]["mrr"].append(mrr)
        results[method]["ndcg"].append(ndcg)


# --------------------------------------------------
# FINAL COMPARISON
# --------------------------------------------------

print("\n\nFINAL RERANKING COMPARISON")
print("=" * 85)

print(
    f"{'Method':<27}"
    f"{'Precision@3':<15}"
    f"{'Recall@3':<13}"
    f"{'MRR@3':<12}"
    f"{'nDCG@3':<12}"
)

print("-" * 85)

final_results = {}

for method in methods:

    metrics = results[method]

    summary = {
        "precision_at_3": sum(metrics["precision"]) / len(metrics["precision"]),
        "recall_at_3": sum(metrics["recall"]) / len(metrics["recall"]),
        "mrr_at_3": sum(metrics["mrr"]) / len(metrics["mrr"]),
        "ndcg_at_3": sum(metrics["ndcg"]) / len(metrics["ndcg"])
    }

    final_results[method] = summary

    print(
        f"{method:<27}"
        f"{summary['precision_at_3']:<15.4f}"
        f"{summary['recall_at_3']:<13.4f}"
        f"{summary['mrr_at_3']:<12.4f}"
        f"{summary['ndcg_at_3']:<12.4f}"
    )


average_candidate_recall = (
    sum(candidate_recall_scores) / len(candidate_recall_scores)
)

print("\nAverage candidate Recall@5:", f"{average_candidate_recall:.4f}")

# Save results for reproducibility.
output_path = PROJECT_ROOT / "evaluation" / "reranking_results.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "cross_encoder": CROSS_ENCODER_NAME,
            "candidate_k": CANDIDATE_K,
            "evaluation_questions": len(answerable_questions),
            "average_candidate_recall_at_5": average_candidate_recall,
            "results": final_results
        },
        file,
        indent=4
    )

print("\nResults saved to:", output_path)
print("\nEvaluation completed.")
