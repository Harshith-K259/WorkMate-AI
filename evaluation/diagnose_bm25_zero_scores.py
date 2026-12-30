
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

CHUNKS_PATH = (
    BASE_DIR / "data" / "processed" / "handbook_chunks.json"
)

QUESTIONS_PATH = (
    BASE_DIR / "evaluation" / "heldout_retrieval_questions.json"
)

TOP_K_BM25 = 5


# -----------------------------------------
# EXACT CURRENT TOKENIZER
# -----------------------------------------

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


# -----------------------------------------
# LOAD DATA
# -----------------------------------------

with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
    questions = json.load(file)


chunk_ids = [chunk["id"] for chunk in chunks]

documents = [chunk["text"] for chunk in chunks]

tokenized_documents = [
    tokenize(document)
    for document in documents
]

bm25 = BM25Okapi(tokenized_documents)


# -----------------------------------------
# DIAGNOSE BM25 RESULTS
# -----------------------------------------

total_zero_candidates = 0
total_top_candidates = 0
questions_with_zero_scores = 0

print("\nWORKMATE AI - BM25 ZERO-SCORE DIAGNOSTIC")
print("=" * 55)

for item in questions:

    question = item["question"]

    query_tokens = tokenize(question)

    scores = bm25.get_scores(query_tokens)

    top_indices = scores.argsort()[::-1][:TOP_K_BM25]

    zero_count = sum(
        1 for index in top_indices
        if scores[index] <= 0
    )

    total_zero_candidates += zero_count
    total_top_candidates += len(top_indices)

    if zero_count > 0:
        questions_with_zero_scores += 1

    print(f"\nQuestion: {question}")
    print(f"Query tokens: {query_tokens}")
    print(f"Zero-score candidates: {zero_count}/{len(top_indices)}")

    for index in top_indices:

        print(
            f"  {chunk_ids[index]} | "
            f"BM25 score: {scores[index]:.4f}"
        )


# -----------------------------------------
# SUMMARY
# -----------------------------------------

print("\n" + "=" * 55)
print("SUMMARY")
print("=" * 55)

print(f"Total questions: {len(questions)}")

print(
    f"Questions with zero-score candidates: "
    f"{questions_with_zero_scores}"
)

print(
    f"Zero-score candidates: "
    f"{total_zero_candidates}/{total_top_candidates}"
)

if total_top_candidates > 0:

    percentage = (
        total_zero_candidates / total_top_candidates
    ) * 100

    print(f"Zero-score candidate percentage: {percentage:.2f}%")
