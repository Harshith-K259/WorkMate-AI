
import json
from pathlib import Path


RESULTS_FILE = Path("evaluation/heldout_end_to_end_results.json")
GROUND_TRUTH_FILE = Path("evaluation/answer_quality_ground_truth.json")
OUTPUT_FILE = Path("evaluation/answer_fact_review.json")


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


results = load_json(RESULTS_FILE)
ground_truth = load_json(GROUND_TRUTH_FILE)

truth_map = {
    item["question"]: item
    for item in ground_truth
}

review_records = []

for result in results["results"]:

    question = result["question"]
    expected_answerable = result["expected_answerable"]

    record = {
        "question": question,
        "expected_answerable": expected_answerable,
        "predicted_answerable": result["predicted_answerable"],
        "answer": result["answer"],
        "required_facts": [],
        "review_status": "pending"
    }

    if expected_answerable:
        truth = truth_map.get(question)

        if truth is None:
            raise ValueError(
                f"Missing answer-quality ground truth: {question}"
            )

        for fact in truth["required_facts"]:
            record["required_facts"].append({
                "fact": fact,
                "supported": None,
                "review_note": ""
            })

    review_records.append(record)


if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"{OUTPUT_FILE} already exists. "
        "It will not be overwritten."
    )

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(review_records, file, indent=4, ensure_ascii=False)

print("Fact review dataset created successfully.")
print("Questions:", len(review_records))
print("Output:", OUTPUT_FILE)
print("Status: All answerable facts are pending manual review.")
