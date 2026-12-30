
import json
from pathlib import Path
from datetime import datetime, timezone


# ==================================================
# WORKMATE AI - UNIFIED EVALUATION REPORT
# ==================================================

EVALUATION_DIR = Path("evaluation")

OUTPUT_JSON = (
    EVALUATION_DIR / "unified_evaluation_results.json"
)

OUTPUT_MD = (
    EVALUATION_DIR / "unified_evaluation_report.md"
)


# ==================================================
# 1. INPUT FILES
# ==================================================

FILES = {
    "heldout_retrieval": "heldout_retrieval_results.json",
    "reranking": "reranking_results.json",
    "end_to_end": "heldout_end_to_end_results.json",
    "source_quality": "heldout_source_quality_results.json",
    "answer_quality": "heldout_answer_quality_results.json",
    "faithfulness": "faithfulness_benchmark_results.json"
}


# ==================================================
# 2. LOAD JSON FILES
# ==================================================

def load_json(filename):

    path = EVALUATION_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required evaluation file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


data = {}

print("\nWORKMATE AI - UNIFIED EVALUATION")
print("=" * 60)

for key, filename in FILES.items():

    data[key] = load_json(filename)

    print(f"[LOADED] {filename}")


# ==================================================
# 3. EXTRACT EVALUATION RESULTS
# ==================================================

retrieval = data["heldout_retrieval"]
reranking = data["reranking"]
end_to_end = data["end_to_end"]
source_quality = data["source_quality"]
answer_quality = data["answer_quality"]
faithfulness = data["faithfulness"]


# ==================================================
# 4. BUILD UNIFIED REPORT
# ==================================================

report = {

    "project": "WorkMate AI",

    "report_type": "Unified AI System Evaluation",

    "generated_at": datetime.now(
        timezone.utc
    ).isoformat(),

    # ----------------------------------------------
    # RETRIEVAL EVALUATION
    # ----------------------------------------------

    "retrieval_evaluation": {

        "evaluation_type": retrieval.get(
            "evaluation_type"
        ),

        "dataset": retrieval.get("dataset"),

        "configuration": retrieval.get(
            "configuration"
        ),

        "ranking_metrics": retrieval.get(
            "ranking_metrics"
        ),

        "answerability_metrics": retrieval.get(
            "answerability_metrics"
        ),

        "limitations": retrieval.get(
            "limitations", []
        )
    },

    # ----------------------------------------------
    # RERANKING EXPERIMENT
    # ----------------------------------------------

    "reranking_evaluation": {

        "cross_encoder": reranking.get(
            "cross_encoder"
        ),

        "candidate_k": reranking.get(
            "candidate_k"
        ),

        "evaluation_questions": reranking.get(
            "evaluation_questions"
        ),

        "average_candidate_recall_at_5": reranking.get(
            "average_candidate_recall_at_5"
        ),

        "method_results": reranking.get(
            "results"
        ),

        "evaluation_note": (
            "This is the development reranking experiment. "
            "It is separate from the held-out retrieval benchmark."
        )
    },

    # ----------------------------------------------
    # END-TO-END EVALUATION
    # ----------------------------------------------

    "end_to_end_evaluation": {

        "evaluation_type": end_to_end.get(
            "evaluation_type"
        ),

        "total_questions": end_to_end.get(
            "total_questions"
        ),

        "successfully_evaluated": end_to_end.get(
            "successfully_evaluated"
        ),

        "llm_errors": end_to_end.get(
            "llm_errors"
        ),

        "metrics": end_to_end.get(
            "metrics"
        ),

        "limitations": end_to_end.get(
            "limitations", []
        )
    },

    # ----------------------------------------------
    # SOURCE QUALITY EVALUATION
    # ----------------------------------------------

    "source_quality_evaluation": {

        "evaluation_type": source_quality.get(
            "evaluation_type"
        ),

        "retrieval_method": source_quality.get(
            "retrieval_method"
        ),

        "cross_encoder_used": source_quality.get(
            "cross_encoder_used"
        ),

        "total_questions": source_quality.get(
            "total_questions"
        ),

        "metrics": source_quality.get(
            "metrics"
        ),

        "limitations": source_quality.get(
            "limitations", []
        )
    },

    # ----------------------------------------------
    # FACT-LEVEL ANSWER QUALITY
    # ----------------------------------------------

    "answer_quality_evaluation": {

        "dataset_summary": answer_quality.get(
            "dataset_summary"
        ),

        "fact_level_metrics": answer_quality.get(
            "fact_level_metrics"
        ),

        "refusal_metrics": answer_quality.get(
            "refusal_metrics"
        ),

        "answerability_metrics": answer_quality.get(
            "answerability_metrics"
        ),

        "limitations": answer_quality.get(
            "limitations", []
        )
    },

    # ----------------------------------------------
    # FAITHFULNESS EVALUATION
    # ----------------------------------------------

    "faithfulness_evaluation": {

        "dataset": faithfulness.get(
            "dataset"
        ),

        "total_samples": faithfulness.get(
            "total_samples"
        ),

        "successfully_evaluated": faithfulness.get(
            "successfully_evaluated"
        ),

        "failed_samples": faithfulness.get(
            "failed_samples"
        ),

        "average_faithfulness_score": faithfulness.get(
            "average_faithfulness_score"
        ),

        "benchmark_metrics": faithfulness.get(
            "benchmark_metrics"
        ),

        "limitations": [
            "The benchmark contains a small manually labelled dataset.",
            "Faithfulness score measures supported claims in evaluated samples.",
            "The result should not be interpreted as general chatbot accuracy."
        ]
    }
}


# ==================================================
# 5. SAVE UNIFIED JSON REPORT
# ==================================================

with OUTPUT_JSON.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==================================================
# 6. CREATE HUMAN-READABLE MARKDOWN REPORT
# ==================================================

def format_section(title, content):

    return (
        f"\n## {title}\n\n"
        "```json\n"
        + json.dumps(
            content,
            indent=4,
            ensure_ascii=False
        )
        + "\n```\n"
    )


markdown = f"""# WorkMate AI
# Unified Evaluation Report

Generated: {report["generated_at"]}

This report consolidates the existing evaluation results.
No LLM evaluations or API calls were rerun.

"""

markdown += format_section(
    "1. Held-out Retrieval Evaluation",
    report["retrieval_evaluation"]
)

markdown += format_section(
    "2. Cross-Encoder Reranking Experiment",
    report["reranking_evaluation"]
)

markdown += format_section(
    "3. Held-out End-to-End Evaluation",
    report["end_to_end_evaluation"]
)

markdown += format_section(
    "4. Source Quality Evaluation",
    report["source_quality_evaluation"]
)

markdown += format_section(
    "5. Fact-Level Answer Quality Evaluation",
    report["answer_quality_evaluation"]
)

markdown += format_section(
    "6. Faithfulness Evaluation",
    report["faithfulness_evaluation"]
)

markdown += """

## 7. Engineering Interpretation

These evaluations measure different properties of WorkMate AI.

- Retrieval evaluation measures whether relevant evidence is retrieved.
- Reranking evaluation compares retrieval ranking methods.
- End-to-end evaluation measures answerability decisions.
- Source quality measures the relevance of returned source pages.
- Fact-level evaluation measures support for predefined answer facts.
- Faithfulness evaluation measures whether generated claims are supported.

These metrics must be interpreted independently.

## 8. Important Limitations

- The benchmark datasets are relatively small.
- The handbook is fictional sample data.
- Fact-level labels were manually reviewed.
- Faithfulness labels were manually prepared.
- Development and held-out results represent different datasets.
- These experiments do not establish production-level reliability.
- Performance, latency, scalability and cost require separate evaluation.
"""


with OUTPUT_MD.open("w", encoding="utf-8") as file:
    file.write(markdown)


# ==================================================
# 7. DISPLAY SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("UNIFIED EVALUATION REPORT GENERATED")
print("=" * 60)

print("\nEvaluation sections included:")

for section in report:

    if section.endswith("_evaluation"):
        print("[OK]", section.replace("_", " ").title())

print("\nOutput files:")
print("1.", OUTPUT_JSON)
print("2.", OUTPUT_MD)

print("\nExisting evaluation files were not modified.")

print("\nUnified evaluation completed successfully.")
