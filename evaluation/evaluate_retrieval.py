
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

TEST_FILE = BASE_DIR / "evaluation" / "test_questions.json"
DB_PATH = BASE_DIR / "data" / "chroma_db"

# Load test questions
with open(TEST_FILE, "r", encoding="utf-8") as file:
    test_questions = json.load(file)

# Load embedding model
print("Loading evaluation system...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_collection(name="employee_handbook")

# Same provisional threshold used by our chatbot
DISTANCE_THRESHOLD = 1.5

total = len(test_questions)
correct_decisions = 0
relevant_questions = 0
correct_page_retrievals = 0
irrelevant_questions = 0
correct_rejections = 0

print("\nStarting RAG Retrieval Evaluation...\n")

for test in test_questions:

    question = test["question"]
    expected_pages = test["expected_pages"]
    should_retrieve = test["should_retrieve"]

    # Generate question embedding
    question_embedding = model.encode([question]).tolist()

    # Retrieve handbook chunks
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=3
    )
    print("\nTop retrieved results before filtering:")

    for i in range(len(results["documents"][0])):
        print("Page:", results["metadatas"][0][i]["page"])
        print("Distance:", round(results["distances"][0][i], 4))
        print("Content:", results["documents"][0][i][:300])
        print("-" * 40)

    retrieved_pages = []
    retrieved_distances = []

    for i in range(len(results["documents"][0])):

        distance = results["distances"][0][i]

        if distance < DISTANCE_THRESHOLD:
            page = results["metadatas"][0][i]["page"]
            retrieved_pages.append(page)
            retrieved_distances.append(distance)

    # Check retrieval decision
    retrieval_success = len(retrieved_pages) > 0

    if retrieval_success == should_retrieve:
        correct_decisions += 1

    # Check expected page retrieval
    if should_retrieve:

        relevant_questions += 1

        if any(page in expected_pages for page in retrieved_pages):
            correct_page_retrievals += 1
            status = "PASS"
        else:
            status = "FAIL"

    else:

        irrelevant_questions += 1

        if not retrieval_success:
            correct_rejections += 1
            status = "PASS"
        else:
            status = "FAIL"

    print("Question:", question)
    print("Retrieved pages:", retrieved_pages)
    print("Status:", status)
    print("-" * 55)


# Calculate evaluation metrics
decision_accuracy = (correct_decisions / total) * 100

page_hit_rate = (
    correct_page_retrievals / relevant_questions * 100
    if relevant_questions else 0
)

rejection_rate = (
    correct_rejections / irrelevant_questions * 100
    if irrelevant_questions else 0
)

print("\n========== EVALUATION RESULTS ==========")

print(f"Total questions: {total}")
print(f"Correct retrieval decisions: {correct_decisions}/{total}")
print(f"Decision accuracy: {decision_accuracy:.2f}%")

print(
    f"Page hit rate: "
    f"{correct_page_retrievals}/{relevant_questions} "
    f"({page_hit_rate:.2f}%)"
)

print(
    f"Correct rejection rate: "
    f"{correct_rejections}/{irrelevant_questions} "
    f"({rejection_rate:.2f}%)"
)
