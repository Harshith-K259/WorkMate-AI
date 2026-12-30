
import json
import math
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "handbook_chunks.json"

QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "heldout_retrieval_questions.json"

GROUND_TRUTH_PATH = PROJECT_ROOT / "evaluation" / "heldout_retrieval_ground_truth.json"

CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"

OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "heldout_retrieval_results.json"

TOP_K_BM25 = 5
TOP_K_SEMANTIC = 5
TOP_K_FINAL = 3
CANDIDATE_K = 5

RRF_CONSTANT = 60
DISTANCE_THRESHOLD = 1.5

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# ==================================================
# 2. LOAD AND VALIDATE DATA
# ==================================================

print("\nWORKMATE AI - HELD-OUT RETRIEVAL EVALUATION")
print("=" * 75)

with open(CHUNKS_PATH, "r", encoding="utf-8-sig") as f:
    chunks = json.load(f)

with open(QUESTIONS_PATH, "r", encoding="utf-8-sig") as f:
    questions = json.load(f)

with open(GROUND_TRUTH_PATH, "r", encoding="utf-8-sig") as f:
    ground_truth = json.load(f)

if len(questions) != len(ground_truth):
    raise ValueError("Question and ground-truth counts do not match.")

for question_item, truth_item in zip(questions, ground_truth):

    if question_item["question"] != truth_item["question"]:
        raise ValueError("Question order or text mismatch.")

    if question_item["should_retrieve"] != truth_item["should_retrieve"]:
        raise ValueError("Answerability labels do not match.")

    if not isinstance(truth_item["relevant_chunk_ids"], list):
        raise ValueError("Relevant chunk IDs must be a list.")

    if truth_item["should_retrieve"] and not truth_item["relevant_chunk_ids"]:
        raise ValueError("Answerable question has no relevant chunks.")

    if not truth_item["should_retrieve"] and truth_item["relevant_chunk_ids"]:
        raise ValueError("Unanswerable question has relevant chunks.")

chunk_ids = [chunk["id"] for chunk in chunks]
documents = [chunk["text"] for chunk in chunks]

chunk_lookup = {
    chunk["id"]: chunk
    for chunk in chunks
}

valid_chunk_ids = set(chunk_ids)

for item in ground_truth:

    unknown_ids = set(item["relevant_chunk_ids"]) - valid_chunk_ids

    if unknown_ids:
        raise ValueError(f"Unknown chunk IDs: {unknown_ids}")

answerable_questions = [
    item for item in ground_truth
    if item["should_retrieve"]
]

unanswerable_questions = [
    item for item in ground_truth
    if not item["should_retrieve"]
]

print("Total questions:", len(questions))
print("Answerable questions:", len(answerable_questions))
print("Unanswerable questions:", len(unanswerable_questions))
print("Document chunks:", len(chunks))


# ==================================================
# 3. LOAD MODELS AND CHROMADB
# ==================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME
)

print("Loading cross-encoder model...")

cross_encoder = CrossEncoder(
    CROSS_ENCODER_NAME
)

print("Connecting to ChromaDB...")

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name="employee_handbook"
)

stored_ids = set(collection.get()["ids"])

if stored_ids != valid_chunk_ids:
    raise ValueError(
        "ChromaDB IDs do not match handbook_chunks.json."
    )

print("Models and database loaded successfully.")


# ==================================================
# 4. PREPARE BM25
# ==================================================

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


# ==================================================
# 5. RETRIEVAL FUNCTIONS
# ==================================================

def retrieve_all(question):

    # BM25 ranking, matching the chatbot's top 5.
    bm25_scores = bm25.get_scores(
        tokenize(question)
    )

    bm25_indices = bm25_scores.argsort()[::-1][
        :TOP_K_BM25
    ]

    bm25_ids = [
        chunk_ids[index]
        for index in bm25_indices
    ]

    best_bm25_score = float(max(bm25_scores))

    # Semantic search.
    # Retrieve all distances because the chatbot uses
    # all chunks to check the best semantic distance
    # and filter individual RRF candidates.

    embedding = embedding_model.encode(
        [question]
    ).tolist()

    semantic_results = collection.query(
        query_embeddings=embedding,
        n_results=len(chunks)
    )

    all_semantic_ids = semantic_results["ids"][0]

    all_semantic_distances = (
        semantic_results["distances"][0]
    )

    distance_by_id = dict(
        zip(
            all_semantic_ids,
            all_semantic_distances
        )
    )

    semantic_ids = all_semantic_ids[
        :TOP_K_SEMANTIC
    ]

    best_distance = float(
        min(all_semantic_distances)
    )

    # Reproduce the actual chatbot's initial
    # answerability decision.

    predicted_answerable = (
        best_distance < DISTANCE_THRESHOLD
    )

    # Reproduce chatbot RRF.
    rrf_scores = {}

    for rank, chunk_id in enumerate(
        bm25_ids,
        start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (RRF_CONSTANT + rank)
        )

    for rank, chunk_id in enumerate(
        semantic_ids,
        start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (RRF_CONSTANT + rank)
        )

    # Apply the chatbot's individual distance filter.
    filtered_scores = {}

    for chunk_id, score in rrf_scores.items():

        distance = distance_by_id.get(chunk_id)

        if (
            distance is not None
            and distance < DISTANCE_THRESHOLD
        ):
            filtered_scores[chunk_id] = score

    hybrid_ids = [
        chunk_id
        for chunk_id, score in sorted(
            filtered_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )
    ]

    return {
        "bm25_ids": bm25_ids,
        "semantic_ids": semantic_ids,
        "hybrid_ids": hybrid_ids,
        "distance_by_id": distance_by_id,
        "best_distance": best_distance,
        "best_bm25_score": best_bm25_score,
        "predicted_answerable": predicted_answerable
    }


# ==================================================
# 6. CROSS-ENCODER RERANKING
# ==================================================

def rerank_candidates(question, candidate_ids):

    candidate_pairs = []

    for chunk_id in candidate_ids:

        candidate_pairs.append([
            question,
            chunk_lookup[chunk_id]["text"]
        ])

    if not candidate_pairs:
        return []

    scores = cross_encoder.predict(candidate_pairs)

    scored_results = list(
        zip(candidate_ids, scores)
    )

    scored_results.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        chunk_id
        for chunk_id, score in scored_results
    ]


# ==================================================
# 7. METRIC FUNCTIONS
# ==================================================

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


# ==================================================
# 8. RANKING EVALUATION
# ==================================================

methods = [
    "Semantic-only",
    "BM25-only",
    "Hybrid RRF",
    "Hybrid + Cross-encoder"
]

metric_results = {
    method: {
        "precision": [],
        "recall": [],
        "mrr": [],
        "ndcg": []
    }
    for method in methods
}

candidate_recall_scores = []
question_results = []

print("\nSTARTING RANKING EVALUATION")
print("=" * 75)

for item in answerable_questions:

    question = item["question"]
    relevant_ids = set(item["relevant_chunk_ids"])

    retrieval = retrieve_all(question)

    # Cross-encoder reranks the top 5 filtered
    # hybrid candidates. It does not change
    # the chatbot's acceptance decision.

    candidate_ids = retrieval["hybrid_ids"][:CANDIDATE_K]

    reranked_ids = rerank_candidates(
        question,
        candidate_ids
    )

    candidate_recall = recall_at_k(
        candidate_ids,
        relevant_ids,
        CANDIDATE_K
    )

    candidate_recall_scores.append(candidate_recall)

    retrieved_methods = {
        "Semantic-only": retrieval["semantic_ids"],
        "BM25-only": retrieval["bm25_ids"],
        "Hybrid RRF": retrieval["hybrid_ids"],
        "Hybrid + Cross-encoder": reranked_ids
    }

    per_question = {
        "question": question,
        "relevant_chunk_ids": sorted(relevant_ids),
        "candidate_recall_at_5": candidate_recall,
        "methods": {}
    }

    print(f"\nQuestion: {question}")
    print("Relevant chunks:", sorted(relevant_ids))

    for method, retrieved_ids in retrieved_methods.items():

        precision = precision_at_k(
            retrieved_ids, relevant_ids, TOP_K_FINAL
        )

        recall = recall_at_k(
            retrieved_ids, relevant_ids, TOP_K_FINAL
        )

        mrr = reciprocal_rank(
            retrieved_ids, relevant_ids, TOP_K_FINAL
        )

        ndcg = ndcg_at_k(
            retrieved_ids, relevant_ids, TOP_K_FINAL
        )

        metric_results[method]["precision"].append(precision)
        metric_results[method]["recall"].append(recall)
        metric_results[method]["mrr"].append(mrr)
        metric_results[method]["ndcg"].append(ndcg)

        per_question["methods"][method] = {
            "top_3": retrieved_ids[:TOP_K_FINAL],
            "precision_at_3": precision,
            "recall_at_3": recall,
            "mrr_at_3": mrr,
            "ndcg_at_3": ndcg
        }

        print(
            f"{method}: "
            f"P@3={precision:.3f}, "
            f"R@3={recall:.3f}, "
            f"MRR@3={mrr:.3f}, "
            f"nDCG@3={ndcg:.3f}"
        )

    question_results.append(per_question)


# ==================================================
# 9. FINAL RANKING COMPARISON
# ==================================================

final_ranking_results = {}

print("\n\nFINAL HELD-OUT RANKING COMPARISON")
print("=" * 85)

print(
    f"{'Method':<28}"
    f"{'P@3':<12}"
    f"{'R@3':<12}"
    f"{'MRR@3':<12}"
    f"{'nDCG@3':<12}"
)

print("-" * 85)

for method in methods:

    metrics = metric_results[method]

    summary = {
        "precision_at_3": sum(metrics["precision"]) / len(metrics["precision"]),
        "recall_at_3": sum(metrics["recall"]) / len(metrics["recall"]),
        "mrr_at_3": sum(metrics["mrr"]) / len(metrics["mrr"]),
        "ndcg_at_3": sum(metrics["ndcg"]) / len(metrics["ndcg"])
    }

    final_ranking_results[method] = summary

    print(
        f"{method:<28}"
        f"{summary['precision_at_3']:<12.4f}"
        f"{summary['recall_at_3']:<12.4f}"
        f"{summary['mrr_at_3']:<12.4f}"
        f"{summary['ndcg_at_3']:<12.4f}"
    )

average_candidate_recall = (
    sum(candidate_recall_scores) / len(candidate_recall_scores)
)


# ==================================================
# 10. ANSWERABILITY DECISION EVALUATION
# ==================================================

true_accepts = 0
true_rejections = 0
false_accepts = 0
false_rejections = 0

decision_results = []

print("\n\nANSWERABILITY DECISION EVALUATION")
print("=" * 75)

for item in ground_truth:

    question = item["question"]
    expected = item["should_retrieve"]

    retrieval = retrieve_all(question)

    predicted = retrieval["predicted_answerable"]
    best_distance = retrieval["best_distance"]

    if expected and predicted:
        outcome = "TRUE ACCEPT"
        true_accepts += 1

    elif not expected and not predicted:
        outcome = "TRUE REJECTION"
        true_rejections += 1

    elif not expected and predicted:
        outcome = "FALSE ACCEPT"
        false_accepts += 1

    else:
        outcome = "FALSE REJECTION"
        false_rejections += 1

    decision_results.append({
        "question": question,
        "expected_answerable": expected,
        "predicted_answerable": predicted,
        "best_semantic_distance": best_distance,
        "outcome": outcome
    })

    print(f"\nQuestion: {question}")
    print(f"Expected: {expected}")
    print(f"Predicted: {predicted}")
    print(f"Best distance: {best_distance:.6f}")
    print("Outcome:", outcome)


total = len(decision_results)

correct = true_accepts + true_rejections

decision_metrics = {
    "total_questions": total,
    "true_accepts": true_accepts,
    "true_rejections": true_rejections,
    "false_accepts": false_accepts,
    "false_rejections": false_rejections,
    "accuracy": correct / total if total else 0,
    "answerable_recall": (
        true_accepts / (true_accepts + false_rejections)
        if true_accepts + false_rejections else 0
    ),
    "unanswerable_rejection_rate": (
        true_rejections / (true_rejections + false_accepts)
        if true_rejections + false_accepts else 0
    ),
    "false_acceptance_rate": (
        false_accepts / (false_accepts + true_rejections)
        if false_accepts + true_rejections else 0
    ),
    "false_rejection_rate": (
        false_rejections / (false_rejections + true_accepts)
        if false_rejections + true_accepts else 0
    )
}

print("\n\nFINAL ANSWERABILITY RESULTS")
print("=" * 75)

for key, value in decision_metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.2%}")
    else:
        print(f"{key}: {value}")


# ==================================================
# 11. SAVE RESULTS
# ==================================================

output = {
    "evaluation_type": "held-out question-level retrieval evaluation",
    "dataset": {
        "total_questions": len(questions),
        "answerable_questions": len(answerable_questions),
        "unanswerable_questions": len(unanswerable_questions),
        "document_chunks": len(chunks)
    },
    "configuration": {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "cross_encoder": CROSS_ENCODER_NAME,
        "bm25_top_k": TOP_K_BM25,
        "semantic_top_k": TOP_K_SEMANTIC,
        "final_top_k": TOP_K_FINAL,
        "cross_encoder_candidate_k": CANDIDATE_K,
        "rrf_constant": RRF_CONSTANT,
        "distance_threshold": DISTANCE_THRESHOLD
    },
    "ranking_metrics": {
        "averaging": "macro average across answerable questions",
        "relevance": "binary chunk-level relevance",
        "results": final_ranking_results,
        "average_candidate_recall_at_5": average_candidate_recall
    },
    "answerability_metrics": decision_metrics,
    "decision_details": decision_results,
    "ranking_details": question_results,
    "limitations": [
        "The held-out questions use the same sample handbook documents.",
        "The dataset contains only 15 questions.",
        "The distance threshold measures retrieval acceptance, not LLM evidence verification.",
        "Cross-encoder ranking does not change the chatbot's answerability decision.",
        "The cross-encoder evaluates only the top five filtered hybrid candidates."
    ]
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4, ensure_ascii=False)

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nHeld-out evaluation completed successfully.")
