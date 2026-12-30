
import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "handbook_chunks.json"
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "test_questions.json"
CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"

SEMANTIC_THRESHOLD = 1.5


# --------------------------------------------------
# Load handbook chunks
# --------------------------------------------------

with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

documents = [chunk["text"] for chunk in chunks]
chunk_ids = [chunk["id"] for chunk in chunks]


# --------------------------------------------------
# BM25 tokenizer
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
# Load semantic search
# --------------------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name="employee_handbook"
)


# --------------------------------------------------
# Load evaluation questions
# --------------------------------------------------

with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
    test_questions = json.load(file)


# --------------------------------------------------
# Evaluation counters
# --------------------------------------------------

decision_correct = 0

page_hits = 0
answerable_count = 0

unanswerable_count = 0
correct_rejections = 0

# New ranking metrics
hit_at_1_count = 0
reciprocal_rank_sum = 0


print("\nHYBRID SEARCH EVALUATION\n")


# --------------------------------------------------
# Evaluate each question
# --------------------------------------------------

for test in test_questions:

    question = test["question"]
    should_retrieve = test["should_retrieve"]
    expected_pages = test.get("expected_pages", [])

    # ----------------------------------------------
    # BM25 search
    # ----------------------------------------------

    query_tokens = tokenize(question)

    bm25_scores = bm25.get_scores(query_tokens)

    best_bm25_score = max(bm25_scores)

    bm25_indices = bm25_scores.argsort()[::-1][:5]

    # ----------------------------------------------
    # Semantic search
    # ----------------------------------------------

    query_embedding = model.encode(question).tolist()

    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    semantic_ids = semantic_results["ids"][0]

    semantic_distances = semantic_results["distances"][0]

    best_semantic_distance = min(semantic_distances)

    # ----------------------------------------------
    # Reciprocal Rank Fusion (RRF)
    # ----------------------------------------------

    rrf_scores = {}

    # Add BM25 ranking
    for rank, index in enumerate(
        bm25_indices,
        start=1
    ):

        chunk_id = chunk_ids[index]

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (60 + rank)
        )

    # Add semantic ranking
    for rank, chunk_id in enumerate(
        semantic_ids,
        start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (60 + rank)
        )

    # Sort chunks by RRF score
    ranked_chunks = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    top_chunks = ranked_chunks[:3]

    # ----------------------------------------------
    # Relevance decision
    # ----------------------------------------------

    # Accept only when semantic relevance is strong
    accepted = (
        best_semantic_distance < SEMANTIC_THRESHOLD
    )

    # ----------------------------------------------
    # Get retrieved pages
    # ----------------------------------------------

    retrieved_pages = []

    for chunk_id, score in top_chunks:

        for chunk in chunks:

            if chunk["id"] == chunk_id:

                retrieved_pages.append(chunk["page"])
                break

    # ----------------------------------------------
    # Page Hit@3
    # ----------------------------------------------

    page_hit = any(
        page in retrieved_pages
        for page in expected_pages
    )

    # ----------------------------------------------
    # Find first relevant rank
    # ----------------------------------------------

    relevant_rank = None

    for rank, (chunk_id, score) in enumerate(
        ranked_chunks,
        start=1
    ):

        for chunk in chunks:

            if chunk["id"] == chunk_id:

                if chunk["page"] in expected_pages:
                    relevant_rank = rank

                break

        if relevant_rank is not None:
            break

    # ----------------------------------------------
    # Decision accuracy
    # ----------------------------------------------

    if accepted == should_retrieve:
        decision_correct += 1

    # ----------------------------------------------
    # Answerable questions
    # ----------------------------------------------

    if should_retrieve:

        answerable_count += 1

        if page_hit:
            page_hits += 1

        # Hit@1
        if relevant_rank == 1:
            hit_at_1_count += 1

        # Mean Reciprocal Rank contribution
        if relevant_rank is not None:
            reciprocal_rank_sum += 1 / relevant_rank

    # ----------------------------------------------
    # Unanswerable questions
    # ----------------------------------------------

    else:

        unanswerable_count += 1

        if not accepted:
            correct_rejections += 1

    # ----------------------------------------------
    # Print question results
    # ----------------------------------------------

    print(f"Question: {question}")
    print(f"Expected retrieval: {should_retrieve}")
    print(f"Accepted: {accepted}")
    print(f"BM25 score: {best_bm25_score:.4f}")
    print(f"Semantic distance: {best_semantic_distance:.4f}")
    print(f"Retrieved pages: {retrieved_pages}")
    print(f"Expected pages: {expected_pages}")
    print(f"Page Hit@3: {page_hit}")
    print(f"First relevant rank: {relevant_rank}")

    print("-" * 60)


# --------------------------------------------------
# Calculate final metrics
# --------------------------------------------------

total = len(test_questions)

decision_accuracy = (
    decision_correct / total * 100
    if total else 0
)

page_hit_rate = (
    page_hits / answerable_count * 100
    if answerable_count else 0
)

rejection_rate = (
    correct_rejections / unanswerable_count * 100
    if unanswerable_count else 0
)

hit_at_1_rate = (
    hit_at_1_count / answerable_count * 100
    if answerable_count else 0
)

mrr = (
    reciprocal_rank_sum / answerable_count
    if answerable_count else 0
)


# --------------------------------------------------
# Display final results
# --------------------------------------------------

print("\nFINAL HYBRID SEARCH RESULTS")

print(f"Decision accuracy: {decision_accuracy:.2f}%")
print(f"Page Hit@3 rate: {page_hit_rate:.2f}%")
print(f"Correct rejection rate: {rejection_rate:.2f}%")

print(f"Hit@1: {hit_at_1_rate:.2f}%")
print(f"MRR: {mrr:.4f}")
