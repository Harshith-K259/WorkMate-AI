

import json
import re
import math
import os
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openrouter import OpenRouter


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "handbook_chunks.json"

GROUND_TRUTH_PATH = (
    PROJECT_ROOT / "evaluation"
    / "query_expansion_validation_ground_truth.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "evaluation"
    / "query_expansion_validation_results.json"
)

COLLECTION_NAME = "employee_handbook"
MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "openrouter/free"

TOP_K_BM25 = 5
TOP_K_SEMANTIC = 5
TOP_K_FINAL = 3
RRF_CONSTANT = 60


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
# 3. AUTOMATIC QUERY EXPANSION
# ==================================================

def expand_query(client, question):

    response = client.chat.send(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a search query expansion assistant. "
                    "Rewrite the user's question as a search query "
                    "that improves document retrieval. Preserve the "
                    "original meaning. Add useful synonyms, related "
                    "technical terms, and alternative wording. "
                    "Do not answer the question. Do not invent facts, "
                    "numbers, company policies, or specific details. "
                    "Return only one concise search query on one line."
                )
            },
            {
                "role": "user",
                "content": (
                    "Expand this search query:\n"
                    + question
                )
            }
        ],
        stream=False
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError(
            f"Empty expansion received for: {question}"
        )

    expanded = " ".join(str(content).split())

    expanded = expanded.strip("`\"' ")

    if not expanded:
        raise ValueError(
            f"Invalid expansion received for: {question}"
        )

    return expanded


# ==================================================
# 4. RETRIEVAL METRICS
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
# 5. LOAD AND VALIDATE DATA
# ==================================================

print("\nWORKMATE AI - QUERY EXPANSION VALIDATION")
print("=" * 65)

with open(CHUNKS_PATH, encoding="utf-8-sig") as file:
    chunks = json.load(file)

with open(GROUND_TRUTH_PATH, encoding="utf-8-sig") as file:
    ground_truth = json.load(file)

if len(ground_truth) != 15:
    raise ValueError("Expected exactly 15 validation questions.")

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
            "Unanswerable question has relevant chunk IDs."
        )

print("Questions:", len(ground_truth))
print(
    "Answerable:",
    sum(item["should_retrieve"] for item in ground_truth)
)
print(
    "Unanswerable:",
    sum(not item["should_retrieve"] for item in ground_truth)
)


# ==================================================
# 6. LOAD RETRIEVAL MODELS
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
        "ChromaDB IDs do not match the original chunk file."
    )

bm25 = BM25Okapi([
    tokenize(document)
    for document in documents
])

print("Embedding model and ChromaDB loaded.")


# ==================================================
# 7. GENERATE AND SAVE EXPANSIONS
# ==================================================

print("\nGenerating LLM query expansions...")
print("Using OpenRouter model:", LLM_MODEL)

expanded_queries = {}

with OpenRouter(api_key=API_KEY) as llm_client:

    for index, item in enumerate(ground_truth, start=1):

        question = item["question"]

        print(
            f"\nExpanding question {index}/{len(ground_truth)}..."
        )

        expanded_queries[question] = expand_query(
            llm_client,
            question
        )

        print("Original:", question)
        print("Expanded:", expanded_queries[question])


# ==================================================
# 8. RETRIEVAL FUNCTION
# ==================================================

def retrieve(search_query):

    # BM25 retrieval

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

    # Semantic retrieval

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

    # Hybrid retrieval using RRF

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
# 9. RUN COMPARISON
# ==================================================

methods = ["BM25", "Semantic", "Hybrid RRF"]

conditions = [
    "Original query",
    "Expanded query"
]

results = {
    condition: {
        method: {
            "precision": [],
            "recall": [],
            "mrr": [],
            "ndcg": []
        }
        for method in methods
    }
    for condition in conditions
}

details = {
    condition: []
    for condition in conditions
}

for condition in conditions:

    print("\nEvaluating:", condition)

    for item in ground_truth:

        question = item["question"]
        relevant = set(item["relevant_chunk_ids"])

        search_query = (
            question
            if condition == "Original query"
            else expanded_queries[question]
        )

        retrieved = retrieve(search_query)

        question_result = {
            "question": question,
            "should_retrieve": item["should_retrieve"],
            "search_query": search_query,
            "relevant_chunk_ids": sorted(relevant),
            "methods": {}
        }

        for method in methods:

            ranked_ids = retrieved[method]

            method_result = {
                "top_3": ranked_ids[:TOP_K_FINAL]
            }

            # Ranking metrics apply only to answerable questions.

            if item["should_retrieve"]:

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

                method_result.update({
                    "precision_at_3": p,
                    "recall_at_3": r,
                    "mrr_at_3": m,
                    "ndcg_at_3": n
                })

            question_result["methods"][method] = method_result

        details[condition].append(question_result)


# ==================================================
# 10. PRINT SUMMARY
# ==================================================

summary = {}

for condition in conditions:

    summary[condition] = {}

    print("\n" + "=" * 65)
    print(condition)
    print("=" * 65)

    for method, metrics in results[condition].items():

        averages = {
            metric: (
                sum(values) / len(values)
                if values else 0.0
            )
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
# 11. SAVE RESULTS
# ==================================================

output = {
    "experiment": "Automatic LLM query expansion validation",
    "llm_model": LLM_MODEL,
    "embedding_model": MODEL_NAME,
    "collection": COLLECTION_NAME,
    "question_count": len(ground_truth),
    "answerable_question_count": sum(
        item["should_retrieve"]
        for item in ground_truth
    ),
    "unanswerable_question_count": sum(
        not item["should_retrieve"]
        for item in ground_truth
    ),
    "rrf_constant": RRF_CONSTANT,
    "top_k_bm25": TOP_K_BM25,
    "top_k_semantic": TOP_K_SEMANTIC,
    "top_k_final": TOP_K_FINAL,
    "expanded_queries": expanded_queries,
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
print("\nValidation experiment completed.")
