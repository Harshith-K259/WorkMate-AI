
import json
from pathlib import Path


INPUT_FILE = Path(
    "evaluation/answer_fact_review_completed.json"
)

OUTPUT_FILE = Path(
    "evaluation/heldout_answer_quality_results.json"
)


# --------------------------------------------------
# 1. LOAD REVIEW DATA
# --------------------------------------------------

with INPUT_FILE.open("r", encoding="utf-8") as file:
    records = json.load(file)


# --------------------------------------------------
# 2. INITIALIZE METRICS
# --------------------------------------------------

total_questions = len(records)

answerable_questions = 0
unanswerable_questions = 0

total_required_facts = 0
supported_facts = 0
unsupported_facts = 0

correct_refusals = 0

correct_decisions = 0
true_positive = 0
true_negative = 0
false_positive = 0
false_negative = 0

question_results = []


# --------------------------------------------------
# 3. EVALUATE EACH QUESTION
# --------------------------------------------------

for record in records:

    question = record["question"]

    expected = record["expected_answerable"]
    predicted = record["predicted_answerable"]

    if record["review_status"] != "completed":
        raise ValueError(
            f"Review is incomplete: {question}"
        )

    # Answerability decision evaluation
    if expected and predicted:
        true_positive += 1
        correct_decisions += 1

    elif not expected and not predicted:
        true_negative += 1
        correct_decisions += 1

    elif not expected and predicted:
        false_positive += 1

    else:
        false_negative += 1

    # ----------------------------------------------
    # Answerable questions: fact-level evaluation
    # ----------------------------------------------

    if expected:

        answerable_questions += 1

        facts = record["required_facts"]

        question_total = len(facts)
        question_supported = 0

        for fact in facts:

            if not isinstance(fact["supported"], bool):
                raise ValueError(
                    f"Invalid fact review: {fact['fact']}"
                )

            total_required_facts += 1

            if fact["supported"]:
                supported_facts += 1
                question_supported += 1
            else:
                unsupported_facts += 1

        question_coverage = (
            question_supported / question_total
            if question_total > 0 else 0
        )

        question_results.append({
            "question": question,
            "required_facts": question_total,
            "supported_facts": question_supported,
            "unsupported_facts": (
                question_total - question_supported
            ),
            "fact_coverage": round(
                question_coverage, 4
            )
        })

    # ----------------------------------------------
    # Unanswerable questions: refusal evaluation
    # ----------------------------------------------

    else:

        unanswerable_questions += 1

        if record.get("refusal_correct") is not True:
            raise ValueError(
                f"Incorrect refusal review: {question}"
            )

        correct_refusals += 1


# --------------------------------------------------
# 4. CALCULATE FINAL METRICS
# --------------------------------------------------

fact_coverage = (
    supported_facts / total_required_facts
    if total_required_facts else 0
)

macro_fact_coverage = (
    sum(item["fact_coverage"] for item in question_results)
    / len(question_results)
    if question_results else 0
)

refusal_accuracy = (
    correct_refusals / unanswerable_questions
    if unanswerable_questions else 0
)

decision_accuracy = (
    correct_decisions / total_questions
    if total_questions else 0
)

answerable_recall = (
    true_positive / answerable_questions
    if answerable_questions else 0
)

unanswerable_rejection = (
    true_negative / unanswerable_questions
    if unanswerable_questions else 0
)


# --------------------------------------------------
# 5. BUILD REPORT
# --------------------------------------------------

report = {

    "evaluation_type": "Held-out Fact-Level Answer Quality",

    "dataset_summary": {
        "total_questions": total_questions,
        "answerable_questions": answerable_questions,
        "unanswerable_questions": unanswerable_questions,
        "total_required_facts": total_required_facts
    },

    "fact_level_metrics": {
        "supported_facts": supported_facts,
        "unsupported_facts": unsupported_facts,
        "micro_fact_coverage": round(fact_coverage, 4),
        "macro_fact_coverage": round(
            macro_fact_coverage, 4
        )
    },

    "refusal_metrics": {
        "correct_refusals": correct_refusals,
        "refusal_accuracy": round(
            refusal_accuracy, 4
        )
    },

    "answerability_metrics": {
        "correct_decisions": correct_decisions,
        "decision_accuracy": round(
            decision_accuracy, 4
        ),
        "answerable_recall": round(
            answerable_recall, 4
        ),
        "unanswerable_rejection_rate": round(
            unanswerable_rejection, 4
        ),
        "confusion_matrix": {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative
        }
    },

    "question_level_results": question_results,

    "limitations": [
        "Fact support labels were manually reviewed.",
        "The evaluation uses a small held-out dataset.",
        "The benchmark uses one fictional employee handbook.",
        "These results do not establish production-level reliability.",
        "Fact coverage measures support for predefined facts, not every possible claim."
    ]
}


# --------------------------------------------------
# 6. SAVE REPORT
# --------------------------------------------------

with OUTPUT_FILE.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\nWORKMATE AI - FINAL ANSWER QUALITY REPORT")
print("=" * 55)

print("\nDATASET")
print("Total questions:", total_questions)
print("Answerable questions:", answerable_questions)
print("Unanswerable questions:", unanswerable_questions)

print("\nFACT-LEVEL EVALUATION")
print("Total required facts:", total_required_facts)
print("Supported facts:", supported_facts)
print("Unsupported facts:", unsupported_facts)

print(
    "Micro fact coverage:",
    f"{fact_coverage * 100:.2f}%"
)

print(
    "Macro fact coverage:",
    f"{macro_fact_coverage * 100:.2f}%"
)

print("\nREFUSAL EVALUATION")
print("Correct refusals:", correct_refusals)

print(
    "Refusal accuracy:",
    f"{refusal_accuracy * 100:.2f}%"
)

print("\nANSWERABILITY EVALUATION")

print(
    "Decision accuracy:",
    f"{decision_accuracy * 100:.2f}%"
)

print(
    "Answerable recall:",
    f"{answerable_recall * 100:.2f}%"
)

print(
    "Unanswerable rejection rate:",
    f"{unanswerable_rejection * 100:.2f}%"
)

print("\nCONFUSION MATRIX")
print("True Positive:", true_positive)
print("True Negative:", true_negative)
print("False Positive:", false_positive)
print("False Negative:", false_negative)

print("\nReport saved to:", OUTPUT_FILE)
