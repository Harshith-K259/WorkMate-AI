
import json
import math
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"

QUESTIONS_PATH = (
    PROJECT_ROOT / "evaluation"
    / "heldout_retrieval_questions.json"
)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

TOP_K_BM25 = 5
TOP_K_SEMANTIC = 5
TOP_K_FINAL = 3
RRF_CONSTANT = 60

OUTPUT_PATH = (
    PROJECT_ROOT / "evaluation"
    / "chunking_strategy_comparison.json"
)

EXPERIMENTS = [
    {
        "name": "Original chunking",
        "chunks_path": (
            PROJECT_ROOT / "data" / "processed"
            / "handbook_chunks.json"
        ),
        "ground_truth_path": (
            PROJECT_ROOT / "evaluation"
            / "heldout_retrieval_ground_truth.json"
        ),
        "collection_name": "employee_handbook"
    },
    {
        "name": "Section-aware chunking",
        "chunks_path": (
            PROJECT_ROOT / "data" / "processed"
            / "handbook_chunks_section_experiment.json"
        ),
        "ground_truth_path": (
            PROJECT_ROOT / "evaluation"
            / "section_experiment_ground_truth.json"
        ),
        "collection_name": "employee_handbook_section_exp_v1"
    }
]


# ==================================================
# 2. METRIC FUNCTIONS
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

    return dcg / idcg if idcg else 0.0


# ==================================================
# 3. TOKENIZATION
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
# 4. LOAD COMMON QUESTIONS
# ==================================================

with open(
    QUESTIONS_PATH,
    "r",
    encoding="utf-8-sig"
) as file:

    questions = json.load(file)

print("\nWORKMATE AI - CHUNKING STRATEGY COMPARISON")
print("=" * 75)

print("Total questions:", len(questions))
print("Answerable:", sum(q["should_retrieve"] for q in questions))
print("Unanswerable:", sum(not q["should_retrieve"] for q in questions))


# ==================================================
# 5. LOAD MODELS AND DATABASE
# ==================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME
)

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

print("Embedding model and database loaded.")


# ==================================================
# 6. EVALUATE ONE CHUNKING STRATEGY
# ==================================================

def evaluate_experiment(experiment):

    name = experiment["name"]

    print("\n" + "=" * 75)
    print("EVALUATING:", name)
    print("=" * 75)

    with open(
        experiment["chunks_path"],
        "r",
        encoding="utf-8-sig"
    ) as file:

        chunks = json.load(file)

    with open(
        experiment["ground_truth_path"],
        "r",
        encoding="utf-8-sig"
    ) as file:

        ground_truth = json.load(file)

    if len(ground_truth) != len(questions):
        raise ValueError(
            f"{name}: question and ground-truth counts differ."
        )

    # Validate question order and answerability labels.
    for question_item, truth_item in zip(
        questions,
        ground_truth
    ):

        if question_item["question"] != truth_item["question"]:
            raise ValueError(
                f"{name}: question mismatch."
            )

        if (
            question_item["should_retrieve"]
            != truth_item["should_retrieve"]
        ):
            raise ValueError(
                f"{name}: answerability mismatch."
            )

    chunk_ids = [chunk["id"] for chunk in chunks]

    documents = [chunk["text"] for chunk in chunks]

    chunk_lookup = {
        chunk["id"]: chunk
        for chunk in chunks
    }

    valid_ids = set(chunk_ids)

    for item in ground_truth:

        unknown_ids = (
            set(item["relevant_chunk_ids"]) - valid_ids
        )

        if unknown_ids:
            raise ValueError(
                f"{name}: unknown relevant IDs: {unknown_ids}"
            )

        if item["should_retrieve"] and not item["relevant_chunk_ids"]:
            raise ValueError(
                f"{name}: answerable question has no labels."
            )

        if not item["should_retrieve"] and item["relevant_chunk_ids"]:
            raise ValueError(
                f"{name}: unanswerable question has relevance labels."
            )

    # Connect to the correct collection.
    collection = client.get_collection(
        name=experiment["collection_name"]
    )

    stored_ids = set(collection.get()["ids"])

    if stored_ids != valid_ids:
        raise ValueError(
            f"{name}: ChromaDB IDs do not match chunk file."
        )

    # Build BM25 for this chunking strategy.
    bm25 = BM25Okapi([
        tokenize(document)
        for document in documents
    ])

    answerable_items = [
        item for item in ground_truth
        if item["should_retrieve"]
    ]

    methods = [
        "Semantic-only",
        "BM25-only",
        "Hybrid RRF"
    ]

    metrics = {
        method: {
            "precision": [],
            "recall": [],
            "mrr": [],
            "ndcg": []
        }
        for method in methods
    }

    question_results = []

    # ----------------------------------------------
    # RETRIEVE AND EVALUATE
    # ----------------------------------------------

    for item in answerable_items:

        question = item["question"]

        relevant_ids = set(
            item["relevant_chunk_ids"]
        )

        # BM25 retrieval.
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

        # Semantic retrieval.
        query_embedding = embedding_model.encode(
            [question]
        ).tolist()

        semantic_results = collection.query(
            query_embeddings=query_embedding,
            n_results=len(chunks)
        )

        all_semantic_ids = semantic_results["ids"][0]

        semantic_ids = all_semantic_ids[
            :TOP_K_SEMANTIC
        ]

        # Hybrid Reciprocal Rank Fusion.
        # No distance threshold is applied here.
        # This keeps ranking comparison independent
        # of threshold calibration.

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

        hybrid_ids = [
            chunk_id
            for chunk_id, score in sorted(
                rrf_scores.items(),
                key=lambda pair: pair[1],
                reverse=True
            )
        ]

        retrieved_methods = {
            "Semantic-only": semantic_ids,
            "BM25-only": bm25_ids,
            "Hybrid RRF": hybrid_ids
        }

        per_question = {
            "question": question,
            "relevant_chunk_ids": sorted(relevant_ids),
            "methods": {}
        }

        for method, retrieved_ids in retrieved_methods.items():

            precision = precision_at_k(
                retrieved_ids,
                relevant_ids,
                TOP_K_FINAL
            )

            recall = recall_at_k(
                retrieved_ids,
                relevant_ids,
                TOP_K_FINAL
            )

            mrr = reciprocal_rank(
                retrieved_ids,
                relevant_ids,
                TOP_K_FINAL
            )

            ndcg = ndcg_at_k(
                retrieved_ids,
                relevant_ids,
                TOP_K_FINAL
            )

            metrics[method]["precision"].append(precision)
            metrics[method]["recall"].append(recall)
            metrics[method]["mrr"].append(mrr)
            metrics[method]["ndcg"].append(ndcg)

            per_question["methods"][method] = {
                "top_3": retrieved_ids[:TOP_K_FINAL],
                "precision_at_3": precision,
                "recall_at_3": recall,
                "mrr_at_3": mrr,
                "ndcg_at_3": ndcg
            }

        question_results.append(per_question)

    # ----------------------------------------------
    # CALCULATE MACRO AVERAGES
    # ----------------------------------------------

    summaries = {}

    print("\nRanking results:")
    print("-" * 75)

    print(
        f"{'Method':<20}"
        f"{'P@3':<12}"
        f"{'R@3':<12}"
        f"{'MRR@3':<12}"
        f"{'nDCG@3':<12}"
    )

    for method in methods:

        values = metrics[method]

        summary = {
            "precision_at_3": (
                sum(values["precision"]) / len(values["precision"])
            ),
            "recall_at_3": (
                sum(values["recall"]) / len(values["recall"])
            ),
            "mrr_at_3": (
                sum(values["mrr"]) / len(values["mrr"])
            ),
            "ndcg_at_3": (
                sum(values["ndcg"]) / len(values["ndcg"])
            )
        }

        summaries[method] = summary

        print(
            f"{method:<20}"
            f"{summary['precision_at_3']:<12.4f}"
            f"{summary['recall_at_3']:<12.4f}"
            f"{summary['mrr_at_3']:<12.4f}"
            f"{summary['ndcg_at_3']:<12.4f}"
        )

    return {
        "name": name,
        "collection": experiment["collection_name"],
        "chunk_count": len(chunks),
        "answerable_question_count": len(answerable_items),
        "ranking_metrics": summaries,
        "ranking_details": question_results
    }


# ==================================================
# 7. RUN BOTH EXPERIMENTS
# ==================================================

results = []

for experiment in EXPERIMENTS:

    result = evaluate_experiment(experiment)

    results.append(result)


# ==================================================
# 8. FINAL COMPARISON
# ==================================================

print("\n\nFINAL CHUNKING COMPARISON")
print("=" * 85)

for result in results:

    print(
        f"\n{result['name']} "
        f"({result['chunk_count']} chunks)"
    )

    for method, values in result["ranking_metrics"].items():

        print(
            f"{method:<20}"
            f"P@3={values['precision_at_3']:.4f} | "
            f"R@3={values['recall_at_3']:.4f} | "
            f"MRR@3={values['mrr_at_3']:.4f} | "
            f"nDCG@3={values['ndcg_at_3']:.4f}"
        )


# ==================================================
# 9. SAVE RESULTS
# ==================================================

output = {
    "evaluation_type": "controlled chunking strategy comparison",
    "questions": len(questions),
    "answerable_questions": sum(
        q["should_retrieve"] for q in questions
    ),
    "unanswerable_questions": sum(
        not q["should_retrieve"] for q in questions
    ),
    "configuration": {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "bm25_top_k": TOP_K_BM25,
        "semantic_top_k": TOP_K_SEMANTIC,
        "final_top_k": TOP_K_FINAL,
        "rrf_constant": RRF_CONSTANT,
        "distance_threshold_applied": False,
        "cross_encoder_used": False
    },
    "results": results,
    "limitations": [
        "Only ten answerable questions are used for ranking metrics.",
        "Both strategies use the same sample handbook.",
        "Ground-truth relevance labels are manually mapped.",
        "No semantic distance threshold is applied to ranking.",
        "Answerability and end-to-end LLM performance are not evaluated here."
    ]
}

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        output,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nComparison saved to:")
print(OUTPUT_PATH)

print("\nChunking comparison completed successfully.")
