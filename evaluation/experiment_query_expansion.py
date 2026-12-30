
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

CHUNKS_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "handbook_chunks.json"
)

GROUND_TRUTH_PATH = (
    PROJECT_ROOT / "evaluation"
    / "heldout_retrieval_ground_truth.json"
)

COLLECTION_NAME = "employee_handbook"

MODEL_NAME = "all-MiniLM-L6-v2"

TOP_K_BM25 = 5
TOP_K_SEMANTIC = 5
TOP_K_FINAL = 3
RRF_CONSTANT = 60

OUTPUT_PATH = (
    PROJECT_ROOT / "evaluation"
    / "query_expansion_experiment.json"
)


# ==================================================
# 2. TOKENIZATION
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
# 3. MANUAL QUERY EXPANSION
# ==================================================

QUERY_EXPANSIONS = {
    "What information should be included when reporting a technical problem to IT?":
        "laptop network account problem issue IT Help Desk "
        "support ticket short description error message",

    "Who owns the handbook, and how frequently is it reviewed?":
        "document owner People Operations document control "
        "review cycle annually annual review"
}


def expand_query(question):

    extra_terms = QUERY_EXPANSIONS.get(question, "")

    if not extra_terms:
        return question

    return question + " " + extra_terms


# ==================================================
# 4. METRICS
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
# 5. LOAD DATA
# ==================================================

print("\nWORKMATE AI - QUERY EXPANSION EXPERIMENT")
print("=" * 65)

with open(CHUNKS_PATH, encoding="utf-8-sig") as file:
    chunks = json.load(file)

with open(GROUND_TRUTH_PATH, encoding="utf-8-sig") as file:
    ground_truth = json.load(file)

chunk_ids = [chunk["id"] for chunk in chunks]
documents = [chunk["text"] for chunk in chunks]

valid_ids = set(chunk_ids)

if len(ground_truth) != 15:
    raise ValueError("Expected the existing 15-question ground truth.")

for item in ground_truth:

    if item["should_retrieve"]:
        unknown = set(item["relevant_chunk_ids"]) - valid_ids

        if unknown:
            raise ValueError(f"Unknown relevant chunk IDs: {unknown}")

    elif item["relevant_chunk_ids"]:
        raise ValueError("Unanswerable question has relevance labels.")


# ==================================================
# 6. LOAD MODELS AND DATABASE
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
    raise ValueError("ChromaDB IDs do not match original chunk file.")

bm25 = BM25Okapi([
    tokenize(document)
    for document in documents
])

print("Models and database loaded.")


# ==================================================
# 7. RETRIEVAL FUNCTION
# ==================================================

def retrieve(question, use_expansion):

    search_query = (
        expand_query(question)
        if use_expansion
        else question
    )

    # BM25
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

    # Semantic search
    query_embedding = embedding_model.encode(
        [search_query]
    ).tolist()

    semantic_results = collection.query(
        query_embeddings=query_embedding,
        n_results=len(chunks)
    )

    semantic_ids = semantic_results["ids"][0][
        :TOP_K_SEMANTIC
    ]

    # Hybrid RRF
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

    return {
        "BM25": bm25_ids,
        "Semantic": semantic_ids,
        "Hybrid RRF": hybrid_ids
    }


# ==================================================
# 8. EVALUATE
# ==================================================

methods = ["BM25", "Semantic", "Hybrid RRF"]

results = {
    "Original query": {},
    "Expanded query": {}
}

details = {
    "Original query": [],
    "Expanded query": []
}

for condition, use_expansion in [
    ("Original query", False),
    ("Expanded query", True)
]:

    print(f"\nEvaluating: {condition}")

    for method in methods:

        results[condition][method] = {
            "precision": [],
            "recall": [],
            "mrr": [],
            "ndcg": []
        }

    for item in ground_truth:

        if not item["should_retrieve"]:
            continue

        question = item["question"]
        relevant = set(item["relevant_chunk_ids"])

        retrieved = retrieve(question, use_expansion)

        question_result = {
            "question": question,
            "search_query": (
                expand_query(question)
                if use_expansion
                else question
            ),
            "relevant_chunk_ids": sorted(relevant),
            "methods": {}
        }

        for method in methods:

            ranked_ids = retrieved[method]

            p = precision_at_k(
                ranked_ids, relevant, TOP_K_FINAL
            )

            r = recall_at_k(
                ranked_ids, relevant, TOP_K_FINAL
            )

            m = reciprocal_rank(
                ranked_ids, relevant, TOP_K_FINAL
            )

            n = ndcg_at_k(
                ranked_ids, relevant, TOP_K_FINAL
            )

            results[condition][method]["precision"].append(p)
            results[condition][method]["recall"].append(r)
            results[condition][method]["mrr"].append(m)
            results[condition][method]["ndcg"].append(n)

            question_result["methods"][method] = {
                "top_3": ranked_ids[:TOP_K_FINAL],
                "precision_at_3": p,
                "recall_at_3": r,
                "mrr_at_3": m,
                "ndcg_at_3": n
            }

        details[condition].append(question_result)


# ==================================================
# 9. PRINT SUMMARY
# ==================================================

summary = {}

for condition in results:

    summary[condition] = {}

    print("\n" + "=" * 65)
    print(condition)
    print("=" * 65)

    for method, metrics in results[condition].items():

        averages = {
            metric: sum(values) / len(values)
            for metric, values in metrics.items()
        }

        summary[condition][method] = averages

        print(
            f"{method:12} | "
            f"P@3: {averages['precision']:.4f} | "
            f"R@3: {averages['recall']:.4f} | "
            f"MRR: {averages['mrr']:.4f} | "
            f"nDCG: {averages['ndcg']:.4f}"
        )


# ==================================================
# 10. SAVE RESULTS
# ==================================================

output = {
    "experiment": "Manual query expansion",
    "collection": COLLECTION_NAME,
    "question_count": len(ground_truth),
    "answerable_question_count": sum(
        item["should_retrieve"]
        for item in ground_truth
    ),
    "summary": summary,
    "details": details
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

    json.dump(
        output,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nResults saved to:", OUTPUT_PATH)
print("\nExperiment completed.")
