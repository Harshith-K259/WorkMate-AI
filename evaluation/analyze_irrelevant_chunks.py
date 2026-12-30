
import json
from collections import Counter

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    BASE_DIR / "evaluation" / "heldout_retrieval_results.json"
)

with open(RESULTS_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

ranking_details = data["ranking_details"]

irrelevant_frequency = Counter()
relevant_frequency = Counter()

total_questions = len(ranking_details)

print("\nWORKMATE AI - IRRELEVANT CHUNK ANALYSIS")
print("=" * 75)

for item in ranking_details:

    question = item["question"]

    relevant = set(item["relevant_chunk_ids"])

    hybrid_top3 = item["methods"]["Hybrid RRF"]["top_3"]

    irrelevant = [
        chunk_id
        for chunk_id in hybrid_top3
        if chunk_id not in relevant
    ]

    for chunk_id in relevant:
        relevant_frequency[chunk_id] += 1

    for chunk_id in irrelevant:
        irrelevant_frequency[chunk_id] += 1

    print(f"\nQuestion: {question}")
    print(f"Relevant chunks: {sorted(relevant)}")
    print(f"Hybrid top 3: {hybrid_top3}")
    print(f"Irrelevant chunks: {irrelevant}")


print("\n" + "=" * 75)
print("MOST FREQUENT IRRELEVANT CHUNKS")
print("=" * 75)

for chunk_id, count in irrelevant_frequency.most_common():

    print(
        f"{chunk_id}: appeared in "
        f"{count} irrelevant positions"
    )


print("\n" + "=" * 75)
print("RELEVANT CHUNK FREQUENCY")
print("=" * 75)

for chunk_id, count in relevant_frequency.most_common():

    print(
        f"{chunk_id}: relevant in "
        f"{count} questions"
    )


print("\n" + "=" * 75)
print("SUMMARY")
print("=" * 75)

total_irrelevant = sum(irrelevant_frequency.values())

print(f"Questions analysed: {total_questions}")
print(f"Total irrelevant positions: {total_irrelevant}")
print(
    f"Unique chunks appearing as irrelevant: "
    f"{len(irrelevant_frequency)}"
)
