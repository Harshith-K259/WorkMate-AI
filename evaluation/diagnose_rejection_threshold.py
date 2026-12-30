
import json
import csv
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ---------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

GROUND_TRUTH_FILE = (
    BASE_DIR / "evaluation" / "retrieval_ground_truth.json"
)

DB_PATH = BASE_DIR / "data" / "chroma_db"

DISTANCE_THRESHOLD = 1.5


# ---------------------------------------------
# 2. LOAD GROUND TRUTH
# ---------------------------------------------

with open(GROUND_TRUTH_FILE, "r", encoding="utf-8-sig") as file:
    questions = json.load(file)

print("Total evaluation questions:", len(questions))


# ---------------------------------------------
# 3. LOAD EXISTING MODEL AND DATABASE
# ---------------------------------------------

print("\nLoading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_collection(
    name="employee_handbook"
)

print("Database chunks:", collection.count())


# ---------------------------------------------
# 4. TEST EACH QUESTION
# ---------------------------------------------

results = []

true_accepts = 0
true_rejections = 0
false_accepts = 0
false_rejections = 0

print("\nREJECTION THRESHOLD DIAGNOSTICS")
print("=" * 75)

for item in questions:

    question = item["question"]
    expected_answerable = item["should_retrieve"]

    # Generate question embedding
    question_embedding = model.encode(
        [question]
    ).tolist()

    # Retrieve all chunks, matching chatbot logic
    search_results = collection.query(
        query_embeddings=question_embedding,
        n_results=collection.count()
    )

    distances = search_results["distances"][0]

    # Closest semantic distance
    best_distance = min(distances)

    # Apply existing threshold
    predicted_answerable = (
        best_distance < DISTANCE_THRESHOLD
    )

    # Classify the decision
    if expected_answerable and predicted_answerable:
        outcome = "TRUE ACCEPT"
        true_accepts += 1

    elif not expected_answerable and not predicted_answerable:
        outcome = "TRUE REJECTION"
        true_rejections += 1

    elif not expected_answerable and predicted_answerable:
        outcome = "FALSE ACCEPT"
        false_accepts += 1

    else:
        outcome = "FALSE REJECTION"
        false_rejections += 1

    results.append({
        "question": question,
        "expected_answerable": expected_answerable,
        "best_distance": round(float(best_distance), 6),
        "predicted_answerable": predicted_answerable,
        "outcome": outcome
    })

    print(f"\nQuestion: {question}")
    print(f"Expected answerable: {expected_answerable}")
    print(f"Best semantic distance: {best_distance:.6f}")
    print(f"Predicted answerable: {predicted_answerable}")
    print(f"Result: {outcome}")


# ---------------------------------------------
# 5. CALCULATE CLASSIFICATION METRICS
# ---------------------------------------------

total = len(results)

correct = true_accepts + true_rejections

accuracy = correct / total if total else 0

answerable_recall = (
    true_accepts / (true_accepts + false_rejections)
    if (true_accepts + false_rejections) else 0
)

rejection_rate = (
    true_rejections / (true_rejections + false_accepts)
    if (true_rejections + false_accepts) else 0
)

false_acceptance_rate = (
    false_accepts / (false_accepts + true_rejections)
    if (false_accepts + true_rejections) else 0
)


# ---------------------------------------------
# 6. DISPLAY RESULTS
# ---------------------------------------------

print("\n\nFINAL REJECTION EVALUATION")
print("=" * 75)

print("Total questions:", total)
print("True accepts:", true_accepts)
print("True rejections:", true_rejections)
print("False accepts:", false_accepts)
print("False rejections:", false_rejections)

print(f"\nDecision accuracy: {accuracy:.2%}")
print(f"Answerable recall: {answerable_recall:.2%}")
print(f"Unanswerable rejection rate: {rejection_rate:.2%}")
print(f"False acceptance rate: {false_acceptance_rate:.2%}")


# ---------------------------------------------
# 7. SAVE DIAGNOSTIC RESULTS
# ---------------------------------------------

output_file = (
    BASE_DIR / "evaluation" / "rejection_diagnostics.csv"
)

with open(output_file, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "question",
        "expected_answerable",
        "best_distance",
        "predicted_answerable",
        "outcome"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)

print("\nDetailed results saved to:")
print(output_file)
