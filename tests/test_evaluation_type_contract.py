
import pytest

import src.learning.practice_evaluator as evaluator


# ---------------------------------------------------------
# TEST DATA
# ---------------------------------------------------------

def make_legacy_evaluation():
    return {
        "score": 85.0,
        "strengths": [
            "Correct explanation of the concept."
        ],
        "areas_to_improve": [
            "Include another practical example."
        ],
        "feedback": "Good understanding.",
        "reasoning": "The answer is mostly correct.",
        "evaluation_type": "General - Legacy"
    }


def make_v6_evaluation():
    return {
        "score": 100.0,
        "criterion_scores": [
            {
                "criterion_id": "essential_1",
                "category": "essential",
                "concept": "Python variables",
                "maximum_marks": 100,
                "criterion_version": "V6",
                "demonstrated": True,
                "awarded_marks": 100,
                "requirement_results": [
                    {
                        "requirement_index": 1,
                        "demonstrated": True,
                        "evidence_quote": (
                            "Python stores values in variables."
                        )
                    }
                ],
                "exclusion_results": [],
                "all_requirements_met": True,
                "any_exclusion_applies": False,
                "evidence_quote": None,
                "reason": (
                    "The answer demonstrates the concept."
                ),
                "evidence_validated": True,
                "semantic_assessment": "AI evaluated",
                "marking_method": "Python"
            }
        ],
        "strengths": [
            "Python variables: demonstrated."
        ],
        "areas_to_improve": [
            "Continue practising."
        ],
        "feedback": "All criteria were demonstrated.",
        "reasoning": "Marks were calculated by Python.",
        "evaluation_type": evaluator.EVALUATION_VERSION
    }


# ---------------------------------------------------------
# TEST 1: V6 MUST INCLUDE CRITERION SCORES
# ---------------------------------------------------------

def test_v6_evaluation_without_criterion_scores_is_rejected():
    evaluation = make_v6_evaluation()

    del evaluation["criterion_scores"]

    with pytest.raises(ValueError):
        evaluator.validate_evaluation_for_persistence(
            evaluation
        )


# ---------------------------------------------------------
# TEST 2: GENERAL LEGACY MAY OMIT CRITERION SCORES
# ---------------------------------------------------------

def test_general_legacy_without_criterion_scores_is_accepted():
    evaluation = make_legacy_evaluation()

    result = evaluator.validate_evaluation_for_persistence(
        evaluation
    )

    assert result["evaluation_type"] == "General - Legacy"
    assert result["score"] == 85.0


# ---------------------------------------------------------
# TEST 3: GENERAL DEFAULT MAY OMIT CRITERION SCORES
# ---------------------------------------------------------

def test_general_default_without_criterion_scores_is_accepted():
    evaluation = make_legacy_evaluation()

    del evaluation["evaluation_type"]

    result = evaluator.validate_evaluation_for_persistence(
        evaluation
    )

    assert result["evaluation_type"] == "General"
    assert result["score"] == 85.0


# ---------------------------------------------------------
# TEST 4: LEGACY WITH CRITERION SCORES MUST VALIDATE THEM
# ---------------------------------------------------------

def test_legacy_with_valid_criterion_scores_is_accepted():
    v6_evaluation = make_v6_evaluation()

    evaluation = make_legacy_evaluation()
    evaluation["score"] = v6_evaluation["score"]
    evaluation["criterion_scores"] = (
        v6_evaluation["criterion_scores"]
    )

    result = evaluator.validate_evaluation_for_persistence(
        evaluation
    )

    assert result["evaluation_type"] == "General - Legacy"
    assert result["score"] == 100.0


def test_legacy_with_invalid_criterion_scores_is_rejected():
    evaluation = make_legacy_evaluation()

    evaluation["criterion_scores"] = []

    with pytest.raises(ValueError):
        evaluator.validate_evaluation_for_persistence(
            evaluation
        )


# ---------------------------------------------------------
# TEST 5: UNKNOWN EVALUATION TYPES MUST BE REJECTED
# ---------------------------------------------------------

def test_unknown_evaluation_type_without_criteria_is_rejected():
    evaluation = make_legacy_evaluation()
    evaluation["evaluation_type"] = "Unknown Evaluator"

    with pytest.raises(ValueError):
        evaluator.validate_evaluation_for_persistence(
            evaluation
        )
