# WorkMate AI
# Unified Evaluation Report

Generated: 2026-12-08T13:47:31.983497+00:00

This report consolidates the existing evaluation results.
No LLM evaluations or API calls were rerun.


## 1. Held-out Retrieval Evaluation

```json
{
    "evaluation_type": "held-out question-level retrieval evaluation",
    "dataset": {
        "total_questions": 15,
        "answerable_questions": 10,
        "unanswerable_questions": 5,
        "document_chunks": 12
    },
    "configuration": {
        "embedding_model": "all-MiniLM-L6-v2",
        "cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "bm25_top_k": 5,
        "semantic_top_k": 5,
        "final_top_k": 3,
        "cross_encoder_candidate_k": 5,
        "rrf_constant": 60,
        "distance_threshold": 1.5
    },
    "ranking_metrics": {
        "averaging": "macro average across answerable questions",
        "relevance": "binary chunk-level relevance",
        "results": {
            "Semantic-only": {
                "precision_at_3": 0.36666666666666664,
                "recall_at_3": 1.0,
                "mrr_at_3": 0.9,
                "ndcg_at_3": 0.9261859507142916
            },
            "BM25-only": {
                "precision_at_3": 0.3333333333333333,
                "recall_at_3": 0.9,
                "mrr_at_3": 0.9,
                "ndcg_at_3": 0.9
            },
            "Hybrid RRF": {
                "precision_at_3": 0.36666666666666664,
                "recall_at_3": 1.0,
                "mrr_at_3": 0.9333333333333333,
                "ndcg_at_3": 0.95
            },
            "Hybrid + Cross-encoder": {
                "precision_at_3": 0.36666666666666664,
                "recall_at_3": 1.0,
                "mrr_at_3": 0.95,
                "ndcg_at_3": 0.9630929753571458
            }
        },
        "average_candidate_recall_at_5": 1.0
    },
    "answerability_metrics": {
        "total_questions": 15,
        "true_accepts": 10,
        "true_rejections": 0,
        "false_accepts": 5,
        "false_rejections": 0,
        "accuracy": 0.6666666666666666,
        "answerable_recall": 1.0,
        "unanswerable_rejection_rate": 0.0,
        "false_acceptance_rate": 1.0,
        "false_rejection_rate": 0.0
    },
    "limitations": [
        "The held-out questions use the same sample handbook documents.",
        "The dataset contains only 15 questions.",
        "The distance threshold measures retrieval acceptance, not LLM evidence verification.",
        "Cross-encoder ranking does not change the chatbot's answerability decision.",
        "The cross-encoder evaluates only the top five filtered hybrid candidates."
    ]
}
```

## 2. Cross-Encoder Reranking Experiment

```json
{
    "cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "candidate_k": 5,
    "evaluation_questions": 22,
    "average_candidate_recall_at_5": 1.0,
    "method_results": {
        "Semantic-only": {
            "precision_at_3": 0.37878787878787873,
            "recall_at_3": 0.9545454545454546,
            "mrr_at_3": 1.0,
            "ndcg_at_3": 0.964831562978678
        },
        "BM25-only": {
            "precision_at_3": 0.36363636363636365,
            "recall_at_3": 0.8863636363636364,
            "mrr_at_3": 0.8106060606060606,
            "ndcg_at_3": 0.8272437662316865
        },
        "Hybrid RRF": {
            "precision_at_3": 0.3939393939393939,
            "recall_at_3": 0.9772727272727273,
            "mrr_at_3": 0.9772727272727273,
            "ndcg_at_3": 0.9721296730561154
        },
        "Hybrid + Cross-encoder": {
            "precision_at_3": 0.4090909090909091,
            "recall_at_3": 1.0,
            "mrr_at_3": 0.9772727272727273,
            "ndcg_at_3": 0.9795750246690748
        }
    },
    "evaluation_note": "This is the development reranking experiment. It is separate from the held-out retrieval benchmark."
}
```

## 3. Held-out End-to-End Evaluation

```json
{
    "evaluation_type": "held_out_end_to_end",
    "total_questions": 15,
    "successfully_evaluated": 15,
    "llm_errors": 0,
    "metrics": {
        "true_accepts": 10,
        "true_rejections": 5,
        "false_accepts": 0,
        "false_rejections": 0,
        "accuracy": 1.0,
        "answerable_recall": 1.0,
        "unanswerable_rejection_rate": 1.0,
        "false_acceptance_rate": 0.0,
        "false_rejection_rate": 0.0
    },
    "limitations": [
        "Evaluation uses one fictional sample employee handbook.",
        "Only 15 held-out questions are tested.",
        "LLM responses may vary between runs.",
        "Results depend on the OpenRouter model available during evaluation."
    ]
}
```

## 4. Source Quality Evaluation

```json
{
    "evaluation_type": "held_out_source_quality",
    "retrieval_method": "Hybrid BM25 + Semantic + RRF",
    "cross_encoder_used": false,
    "total_questions": 15,
    "metrics": {
        "answerable_questions": 10,
        "unanswerable_questions": 5,
        "macro_page_precision": 0.48333333333333334,
        "macro_page_recall": 1.0,
        "evidence_availability_rate": 1.0,
        "extra_page_rate": 0.5238095238095238,
        "total_extra_pages": 11,
        "total_retrieved_page_entries": 21,
        "correct_refusals": 5,
        "unanswerable_refusal_rate": 1.0
    },
    "limitations": [
        "Page-level evaluation only; exact retrieved chunk IDs are not stored in the end-to-end results.",
        "A relevant page does not prove that every answer claim is correct.",
        "Answer factual correctness requires a separate fact-level review.",
        "Unanswerable questions are evaluated for refusal, not page precision or recall."
    ]
}
```

## 5. Fact-Level Answer Quality Evaluation

```json
{
    "dataset_summary": {
        "total_questions": 15,
        "answerable_questions": 10,
        "unanswerable_questions": 5,
        "total_required_facts": 26
    },
    "fact_level_metrics": {
        "supported_facts": 26,
        "unsupported_facts": 0,
        "micro_fact_coverage": 1.0,
        "macro_fact_coverage": 1.0
    },
    "refusal_metrics": {
        "correct_refusals": 5,
        "refusal_accuracy": 1.0
    },
    "answerability_metrics": {
        "correct_decisions": 15,
        "decision_accuracy": 1.0,
        "answerable_recall": 1.0,
        "unanswerable_rejection_rate": 1.0,
        "confusion_matrix": {
            "true_positive": 10,
            "true_negative": 5,
            "false_positive": 0,
            "false_negative": 0
        }
    },
    "limitations": [
        "Fact support labels were manually reviewed.",
        "The evaluation uses a small held-out dataset.",
        "The benchmark uses one fictional employee handbook.",
        "These results do not establish production-level reliability.",
        "Fact coverage measures support for predefined facts, not every possible claim."
    ]
}
```

## 6. Faithfulness Evaluation

```json
{
    "dataset": "faithfulness_benchmark.json",
    "total_samples": 7,
    "successfully_evaluated": 7,
    "failed_samples": [],
    "average_faithfulness_score": 42.86,
    "benchmark_metrics": {
        "evaluated_labelled_samples": 7,
        "correct_predictions": 7,
        "classification_accuracy": 100.0,
        "confusion_matrix": {
            "Faithful": {
                "Faithful": 3,
                "Unfaithful": 0
            },
            "Unfaithful": {
                "Faithful": 0,
                "Unfaithful": 4
            }
        }
    },
    "limitations": [
        "The benchmark contains a small manually labelled dataset.",
        "Faithfulness score measures supported claims in evaluated samples.",
        "The result should not be interpreted as general chatbot accuracy."
    ]
}
```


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
