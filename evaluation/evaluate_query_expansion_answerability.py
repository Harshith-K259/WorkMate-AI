
import json
import re
import math
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "handbook_chunks.json"

GROUND_TRUTH_PATH = (
    PROJECT_ROOT / "evaluation"
    / "query_expansion_validation_ground_truth.json"
)

PREVIOUS_RESULTS_PATH = (
    PROJECT_ROOT / "evaluation"
    / "query_expansion_validation_results.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "evaluation"
    / "query_expansion_answerability_results.json"
)

COLLECTION_NAME = "employee_handbook"
MODEL_NAME = "all-MiniLM-L6-v2"

DISTANCE_THRESHOLD = 1.5

TOP_K_BM25 = 5
TOP_K_SEMANTIC = 5
TOP_K_FINAL = 3
RRF_CONSTANT = 60


# ==================================================
# 2. TOKENIZATION
# Same tokenizer as previous experiment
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


# ==================================================
# 3. RETRIEVAL METRICS
# ==================================================

def precision_at_k(retrieved, relevant, k):

    return sum(
        chunk_id in relevant
        for chunk_id in retrieved[:k]
    ) / k


def recall_at_k(retrieved, relevant, k):

    if not relevant:
        return 0.0

    return sum(
        chunk_id in relevant
        for chunk_id in retrieved[:k]
    ) / len(relevant)


def reciprocal_rank(retrieved, relevant, k):

    for rank, chunk_id in enumerate(
        retrieved[:k], start=1
    ):

        if chunk_id in relevant:
            return 1 / rank

    return 0.0


def ndcg_at_k(retrieved, relevant, k):

    dcg = 0.0

    for rank, chunk_id in enumerate(
        retrieved[:k], start=1
    ):

        if chunk_id in relevant:
            dcg += 1 / math.log2(rank + 1)

    ideal_count = min(len(relevant), k)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


# ==================================================
# 4. LOAD DATA
# ==================================================

print("\nWORKMATE AI - QUERY EXPANSION ANSWERABILITY")
print("=" * 65)

with open(CHUNKS_PATH, encoding="utf-8-sig") as file:
    chunks = json.load(file)

with open(GROUND_TRUTH_PATH, encoding="utf-8-sig") as file:
    ground_truth = json.load(file)

with open(PREVIOUS_RESULTS_PATH, encoding="utf-8-sig") as file:
    previous_results = json.load(file)

expanded_queries = previous_results["expanded_queries"]

if len(ground_truth) != 15:
    raise ValueError("Expected 15 validation questions.")

if len(expanded_queries) != 15:
    raise ValueError("Expected 15 saved expanded queries.")

for item in ground_truth:

    question = item["question"]

    if question not in expanded_queries:
        raise ValueError(
            f"Missing saved expansion for: {question}"
        )

chunk_ids = [chunk["id"] for chunk in chunks]
documents = [chunk["text"] for chunk in chunks]

valid_ids = set(chunk_ids)

for item in ground_truth:

    unknown = (
        set(item["relevant_chunk_ids"]) - valid_ids
    )

    if unknown:
        raise ValueError(
            f"Unknown chunk IDs: {unknown}"
        )

    if not item["should_retrieve"] and item["relevant_chunk_ids"]:
        raise ValueError(
            "Unanswerable question has relevant chunks."
        )

print("Questions:", len(ground_truth))
print("Chunks:", len(chunks))
print("Saved expansions:", len(expanded_queries))


# ==================================================
# 5. LOAD MODELS AND DATABASE
# Read-only access to production collection
# ==================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(MODEL_NAME)

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

stored_ids = set(collection.get()["ids"])

if stored_ids != valid_ids:
    raise ValueError(
        "ChromaDB IDs do not match handbook chunk IDs."
    )

bm25 = BM25Okapi([
    tokenize(document)
    for document in documents
])

print("Embedding model loaded.")
print("Production collection loaded:", collection.name)
print("Collection records:", collection.count())


# ==================================================
# 6. PRODUCTION-EQUIVALENT RETRIEVAL
# ==================================================

def retrieve_production_style(search_query):

    # ----------------------------------------------
    # A. BM25 retrieval
    # ----------------------------------------------

    bm25_scores = bm25.get_scores(
        tokenize(search_query)
    )

    bm25_indices = bm25_scores.argsort()[::-1][
        :TOP_K_BM25
    ]

    bm25_ids = [
        chunk_ids[index]
        for index in bm25_indices
    ]

    # ----------------------------------------------
    # B. Semantic retrieval
    # ----------------------------------------------

    query_embedding = embedding_model.encode(
        [search_query]
    ).tolist()

    semantic_results = collection.query(
        query_embeddings=query_embedding,
        n_results=len(chunks)
    )

    all_semantic_ids = semantic_results["ids"][0]
    all_distances = semantic_results["distances"][0]

    distance_by_id = {
        chunk_id: float(distance)
        for chunk_id, distance in zip(
            all_semantic_ids,
            all_distances
        )
    }

    # Production checks the best distance across
    # ALL chunks, not just the top five.

    best_semantic_distance = min(all_distances)

    # ----------------------------------------------
    # C. Initial production acceptance check
    # ----------------------------------------------

    if best_semantic_distance >= DISTANCE_THRESHOLD:

        return {
            "accepted": False,
            "best_distance": best_semantic_distance,
            "bm25_top5": bm25_ids,
            "semantic_top5": all_semantic_ids[:TOP_K_SEMANTIC],
            "hybrid_top3": [],
            "filtered_candidate_count": 0
        }

    # ----------------------------------------------
    # D. Semantic top five
    # ----------------------------------------------

    semantic_ids = all_semantic_ids[:TOP_K_SEMANTIC]

    # ----------------------------------------------
    # E. Reciprocal Rank Fusion
    # ----------------------------------------------

    rrf_scores = {}

    for rank, chunk_id in enumerate(bm25_ids, start=1):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (RRF_CONSTANT + rank)
        )

    for rank, chunk_id in enumerate(semantic_ids, start=1):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (RRF_CONSTANT + rank)
        )

    hybrid_ids = [
        chunk_id
        for chunk_id, score in sorted(
            rrf_scores.items(),
            key=lambda pair: pair[1],
            reverse=True
        )
    ]

    # ----------------------------------------------
    # F. Production distance filtering
    # ----------------------------------------------

    filtered_ids = [
        chunk_id
        for chunk_id in hybrid_ids
        if distance_by_id[chunk_id] < DISTANCE_THRESHOLD
    ]

    final_ids = filtered_ids[:TOP_K_FINAL]

    return {
        "accepted": True,
        "best_distance": best_semantic_distance,
        "bm25_top5": bm25_ids,
        "semantic_top5": semantic_ids,
        "hybrid_top3": final_ids,
        "filtered_candidate_count": len(filtered_ids)
    }


# ==================================================
# 7. ANSWERABILITY CLASSIFICATION METRICS
# ==================================================

def calculate_classification_metrics(records):

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for record in records:

        expected = record["should_retrieve"]
        predicted = record["accepted"]

        if expected and predicted:
            tp += 1

        elif not expected and not predicted:
            tn += 1

        elif not expected and predicted:
            fp += 1

        elif expected and not predicted:
            fn += 1

    total = tp + tn + fp + fn

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    accuracy = (
        (tp + tn) / total
        if total else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1
    }


# ==================================================
# 8. RUN ORIGINAL VS EXPANDED COMPARISON
# ==================================================

conditions = [
    "Original query",
    "Expanded query"
]

all_results = {}
all_details = {}

for condition in conditions:

    print("\nEvaluating:", condition)

    records = []
    ranking_metrics = {
        "precision": [],
        "recall": [],
        "mrr": [],
        "ndcg": []
    }

    for index, item in enumerate(ground_truth, start=1):

        question = item["question"]
        relevant = set(item["relevant_chunk_ids"])

        search_query = (
            question
            if condition == "Original query"
            else expanded_queries[question]
        )

        retrieval = retrieve_production_style(search_query)

        record = {
            "question": question,
            "search_query": search_query,
            "should_retrieve": item["should_retrieve"],
            "accepted": retrieval["accepted"],
            "best_semantic_distance": retrieval["best_distance"],
            "bm25_top5": retrieval["bm25_top5"],
            "semantic_top5": retrieval["semantic_top5"],
            "hybrid_top3": retrieval["hybrid_top3"],
            "filtered_candidate_count": retrieval["filtered_candidate_count"],
            "relevant_chunk_ids": sorted(relevant)
        }

        # Ranking metrics apply only to answerable questions.

        if item["should_retrieve"]:

            final_ids = retrieval["hybrid_top3"]

            ranking_metrics["precision"].append(
                precision_at_k(final_ids, relevant, TOP_K_FINAL)
            )

            ranking_metrics["recall"].append(
                recall_at_k(final_ids, relevant, TOP_K_FINAL)
            )

            ranking_metrics["mrr"].append(
                reciprocal_rank(final_ids, relevant, TOP_K_FINAL)
            )

            ranking_metrics["ndcg"].append(
                ndcg_at_k(final_ids, relevant, TOP_K_FINAL)
            )

        records.append(record)

        status = (
            "ACCEPTED"
            if retrieval["accepted"]
            else "REJECTED"
        )

        print(
            f"{index:02d}. {status:8} | "
            f"Distance: {retrieval['best_distance']:.4f} | "
            f"{question}"
        )

    classification = calculate_classification_metrics(records)

    ranking_summary = {
        metric: (
            sum(values) / len(values)
            if values else 0.0
        )
        for metric, values in ranking_metrics.items()
    }

    all_results[condition] = {
        "answerability": classification,
        "threshold_filtered_ranking": ranking_summary
    }

    all_details[condition] = records


# ==================================================
# 9. PRINT COMPARISON
# ==================================================

print("\n" + "=" * 65)
print("ANSWERABILITY COMPARISON")
print("=" * 65)

for condition in conditions:

    metrics = all_results[condition]["answerability"]

    print("\n", condition)

    print(
        f"TP: {metrics['true_positive']} | "
        f"TN: {metrics['true_negative']} | "
        f"FP: {metrics['false_positive']} | "
        f"FN: {metrics['false_negative']}"
    )

    print(
        f"Accuracy:    {metrics['accuracy']:.4f}\n"
        f"Precision:   {metrics['precision']:.4f}\n"
        f"Recall:      {metrics['recall']:.4f}\n"
        f"Specificity: {metrics['specificity']:.4f}\n"
        f"F1 Score:    {metrics['f1_score']:.4f}"
    )

    ranking = all_results[condition]["threshold_filtered_ranking"]

    print("\nTHRESHOLD-FILTERED HYBRID RANKING")

    print(
        f"P@3: {ranking['precision']:.4f} | "
        f"R@3: {ranking['recall']:.4f} | "
        f"MRR: {ranking['mrr']:.4f} | "
        f"nDCG: {ranking['ndcg']:.4f}"
    )


# ==================================================
# 10. SAVE RESULTS
# ==================================================

output = {
    "experiment": "Production-equivalent query expansion answerability evaluation",
    "collection": COLLECTION_NAME,
    "embedding_model": MODEL_NAME,
    "distance_metric": "L2 squared Euclidean",
    "distance_threshold": DISTANCE_THRESHOLD,
    "rrf_constant": RRF_CONSTANT,
    "top_k_bm25": TOP_K_BM25,
    "top_k_semantic": TOP_K_SEMANTIC,
    "top_k_final": TOP_K_FINAL,
    "question_count": len(ground_truth),
    "conditions": all_results,
    "details": all_details
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

    json.dump(
        output,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nResults saved to:", OUTPUT_PATH)
print("\nEvaluation completed.")
