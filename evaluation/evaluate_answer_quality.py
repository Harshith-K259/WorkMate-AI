
import json
from pathlib import Path
from datetime import datetime
from statistics import mean


# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

RESULTS_FILE = Path("evaluation/heldout_end_to_end_results.json")
GROUND_TRUTH_FILE = Path("evaluation/heldout_retrieval_ground_truth.json")
CHUNKS_FILE = Path("data/processed/handbook_chunks.json")

OUTPUT_FILE = Path("evaluation/heldout_source_quality_results.json")


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


results_data = load_json(RESULTS_FILE)
ground_truth = load_json(GROUND_TRUTH_FILE)
chunks = load_json(CHUNKS_FILE)

chunk_map = {chunk["id"]: chunk for chunk in chunks}
truth_map = {item["question"]: item for item in ground_truth}


# --------------------------------------------------
# 3. EVALUATE EACH QUESTION
# --------------------------------------------------

question_results = []

answerable_precisions = []
answerable_recalls = []

total_extra_pages = 0
total_retrieved_pages = 0

correct_refusals = 0
total_unanswerable = 0

for item in results_data["results"]:

    question = item["question"]
    truth = truth_map.get(question)

    if truth is None:
        raise ValueError(f"Missing ground truth for: {question}")

    # Expected relevant pages from ground-truth chunks
    expected_pages = set()

    for chunk_id in truth["relevant_chunk_ids"]:
        if chunk_id not in chunk_map:
            raise ValueError(f"Unknown chunk ID: {chunk_id}")

        expected_pages.add(chunk_map[chunk_id]["page"])

    # Pages returned by the actual chatbot
    retrieved_pages = set(item.get("source_pages", []))

    overlap_pages = expected_pages.intersection(retrieved_pages)
    extra_pages = retrieved_pages - expected_pages
    missing_pages = expected_pages - retrieved_pages

    expected_answerable = item["expected_answerable"]
    predicted_answerable = item["predicted_answerable"]

    record = {
        "question": question,
        "expected_answerable": expected_answerable,
        "predicted_answerable": predicted_answerable,
        "expected_pages": sorted(expected_pages),
        "retrieved_pages": sorted(retrieved_pages),
        "relevant_retrieved_pages": sorted(overlap_pages),
        "extra_pages": sorted(extra_pages),
        "missing_pages": sorted(missing_pages)
    }

    if expected_answerable:

        if not expected_pages:
            raise ValueError(
                f"Answerable question has no relevant pages: {question}"
            )

        precision = (
            len(overlap_pages) / len(retrieved_pages)
            if retrieved_pages else 0.0
        )

        recall = len(overlap_pages) / len(expected_pages)

        record["page_precision"] = precision
        record["page_recall"] = recall

        answerable_precisions.append(precision)
        answerable_recalls.append(recall)

        total_extra_pages += len(extra_pages)
        total_retrieved_pages += len(retrieved_pages)

    else:

        total_unanswerable += 1

        if not predicted_answerable:
            correct_refusals += 1

        record["correctly_refused"] = not predicted_answerable
        record["irrelevant_retrieved_page_count"] = len(retrieved_pages)

    question_results.append(record)


# --------------------------------------------------
# 4. CALCULATE METRICS
# --------------------------------------------------

total_answerable = len(answerable_precisions)

metrics = {
    "answerable_questions": total_answerable,
    "unanswerable_questions": total_unanswerable,

    "macro_page_precision": (
        mean(answerable_precisions)
        if answerable_precisions else 0.0
    ),

    "macro_page_recall": (
        mean(answerable_recalls)
        if answerable_recalls else 0.0
    ),

    "evidence_availability_rate": (
        sum(recall > 0 for recall in answerable_recalls)
        / total_answerable
        if total_answerable else 0.0
    ),

    "extra_page_rate": (
        total_extra_pages / total_retrieved_pages
        if total_retrieved_pages else 0.0
    ),

    "total_extra_pages": total_extra_pages,
    "total_retrieved_page_entries": total_retrieved_pages,

    "correct_refusals": correct_refusals,

    "unanswerable_refusal_rate": (
        correct_refusals / total_unanswerable
        if total_unanswerable else 0.0
    )
}


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

output = {
    "evaluation_type": "held_out_source_quality",
    "timestamp": datetime.now().isoformat(),
    "retrieval_method": "Hybrid BM25 + Semantic + RRF",
    "cross_encoder_used": False,
    "total_questions": len(question_results),
    "metrics": metrics,
    "results": question_results,
    "limitations": [
        "Page-level evaluation only; exact retrieved chunk IDs are not stored in the end-to-end results.",
        "A relevant page does not prove that every answer claim is correct.",
        "Answer factual correctness requires a separate fact-level review.",
        "Unanswerable questions are evaluated for refusal, not page precision or recall."
    ]
}

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(output, file, indent=4, ensure_ascii=False)


# --------------------------------------------------
# 6. DISPLAY SUMMARY
# --------------------------------------------------

print("\nWORKMATE AI - SOURCE QUALITY EVALUATION")
print("=" * 55)

for name, value in metrics.items():
    if isinstance(value, float):
        print(f"{name}: {value:.4f} ({value * 100:.2f}%)")
    else:
        print(f"{name}: {value}")

print("\nQUESTION-LEVEL RESULTS")
print("-" * 55)

for index, record in enumerate(question_results, start=1):
    print(f"\nQuestion {index}: {record['question']}")
    print("Expected pages:", record["expected_pages"])
    print("Retrieved pages:", record["retrieved_pages"])
    print("Extra pages:", record["extra_pages"])
    print("Missing pages:", record["missing_pages"])

    if "page_precision" in record:
        print(f"Page precision: {record['page_precision']:.2f}")
        print(f"Page recall: {record['page_recall']:.2f}")
    else:
        print("Correctly refused:", record["correctly_refused"])

print("\nResults saved to:", OUTPUT_FILE)
 