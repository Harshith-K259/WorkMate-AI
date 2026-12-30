
import json
import unittest

from src.learning.learning_activity_generator import (
    parse_learning_response,
    distribute_marks
)

from src.learning.learning_activity_repository import (
    validate_structured_practice_question
)

from src.learning.practice_evaluator import (
    get_stored_practice_rubric,
    parse_json_response,
    parse_v6_requirement_result,
    parse_v6_exclusion_result,
    parse_v6_criterion_response,
    parse_legacy_criterion_response,
    validate_exact_quote,
    parse_legacy_evaluation_response
)


# --------------------------------------------------
# TEST DATA BUILDERS
# --------------------------------------------------

def make_criterion(concept, evidence, excludes=None):
    return {
        "concept": concept,
        "required_evidence": evidence,
        "excludes": excludes or []
    }


def make_question(number, include_optional=True):
    essential = [
        make_criterion(
            f"Essential concept {number}",
            [f"Essential evidence {number}"]
        )
    ]

    optional = (
        [
            make_criterion(
                f"Optional concept {number}",
                [f"Optional evidence {number}"]
            )
        ]
        if include_optional
        else []
    )

    return {
        "question": f"Question {number}?",
        "expected_answer": f"Expected answer {number}.",
        "essential_concepts": essential,
        "optional_concepts": optional,
        "common_misconceptions": []
    }


def make_activity():
    return {
        "title": "Synthetic Validation Activity",
        "lesson": "Synthetic lesson for offline testing.",
        "key_concepts": [
            "Concept one",
            "Concept two",
            "Concept three"
        ],
        "worked_examples": [
            "Worked example one",
            "Worked example two"
        ],
        "practice_questions": [
            make_question(1, True),
            make_question(2, False),
            make_question(3, True)
        ],
        "recap": [
            "Recap one",
            "Recap two",
            "Recap three"
        ]
    }


def make_repository_criterion(
    concept,
    evidence,
    excludes=None,
    marks=100
):
    return {
        "concept": concept,
        "required_evidence": evidence,
        "excludes": excludes or [],
        "marks": marks
    }


def make_repository_question(essential, optional):
    return {
        "question": "Explain the topic.",
        "expected_answer": "Expected explanation.",
        "essential_concepts": essential,
        "optional_concepts": optional,
        "common_misconceptions": []
    }


def make_evaluator_attempt(
    question,
    question_index=1,
    question_text=None
):
    activity = {
        "title": "Synthetic Evaluator Activity",
        "practice_questions": [question]
    }

    return {
        "activity_content": json.dumps(activity),
        "question_index": question_index,
        "question_text": (
            question_text
            if question_text is not None
            else question["question"]
        )
    }


def make_v6_criterion():
    return {
        "criterion_id": "C1",
        "concept": "Database indexing",
        "required_evidence": [
            "Explains how an index improves lookup",
            "Mentions reduced scanning"
        ],
        "excludes": [
            "Claims indexes always improve every operation"
        ]
    }


def make_requirement_result(
    index=1,
    demonstrated=True,
    quote="An index improves lookup speed.",
    reason="The answer explains the lookup benefit."
):
    return {
        "requirement_index": index,
        "demonstrated": demonstrated,
        "evidence_quote": quote,
        "reason": reason
    }


def make_exclusion_result(
    index=1,
    applies=False,
    quote="",
    reason="The answer does not contain this misconception."
):
    return {
        "exclusion_index": index,
        "applies": applies,
        "evidence_quote": quote,
        "reason": reason
    }


def make_v6_response(
    criterion_id="C1",
    requirement_results=None,
    exclusion_results=None,
    reason="The criterion was evaluated."
):
    if requirement_results is None:
        requirement_results = [
            make_requirement_result(
                1,
                True,
                "An index improves lookup speed."
            ),
            make_requirement_result(
                2,
                True,
                "It reduces full table scanning."
            )
        ]

    if exclusion_results is None:
        exclusion_results = [
            make_exclusion_result()
        ]

    return {
        "criterion_id": criterion_id,
        "requirement_results": requirement_results,
        "exclusion_results": exclusion_results,
        "reason": reason
    }


def make_legacy_evaluation():
    return {
        "score": 85,
        "strengths": [
            "Explains the main concept."
        ],
        "areas_to_improve": [
            "Add a practical example."
        ],
        "feedback": "Good explanation.",
        "reasoning": "The response demonstrates understanding."
    }


# --------------------------------------------------
# GENERATOR TESTS
# --------------------------------------------------

class LearningActivityGeneratorTests(unittest.TestCase):

    def test_complete_activity_parsing(self):
        parsed = parse_learning_response(
            json.dumps(make_activity())
        )

        self.assertIsInstance(parsed, dict)

        self.assertEqual(
            len(parsed["practice_questions"]),
            3
        )

    def test_optional_rubric_mark_allocation(self):
        parsed = parse_learning_response(
            json.dumps(make_activity())
        )

        question = parsed["practice_questions"][0]

        self.assertEqual(
            question["essential_concepts"][0]["marks"],
            80
        )

        self.assertEqual(
            question["optional_concepts"][0]["marks"],
            20
        )

    def test_essential_only_rubric_mark_allocation(self):
        parsed = parse_learning_response(
            json.dumps(make_activity())
        )

        question = parsed["practice_questions"][1]

        self.assertEqual(
            question["essential_concepts"][0]["marks"],
            100
        )

        self.assertEqual(
            question["optional_concepts"],
            []
        )

    def test_every_question_totals_100_marks(self):
        parsed = parse_learning_response(
            json.dumps(make_activity())
        )

        for question in parsed["practice_questions"]:

            total = sum(
                criterion["marks"]
                for field in (
                    "essential_concepts",
                    "optional_concepts"
                )
                for criterion in question[field]
            )

            self.assertEqual(total, 100)

    def test_deterministic_remainder_distribution(self):
        self.assertEqual(
            distribute_marks(80, 3),
            [27, 27, 26]
        )

        self.assertEqual(
            distribute_marks(20, 2),
            [10, 10]
        )

    def test_boolean_marks_rejected(self):
        activity = make_activity()

        activity["practice_questions"][0][
            "essential_concepts"
        ][0]["marks"] = True

        with self.assertRaises(ValueError):
            from src.learning.learning_activity_generator import (
                validate_learning_activity
            )

            validate_learning_activity(activity)

    def test_zero_marks_rejected(self):
        activity = make_activity()

        activity["practice_questions"][0][
            "essential_concepts"
        ][0]["marks"] = 0

        with self.assertRaises(ValueError):
            from src.learning.learning_activity_generator import (
                validate_learning_activity
            )

            validate_learning_activity(activity)

    def test_negative_marks_rejected(self):
        activity = make_activity()

        activity["practice_questions"][0][
            "essential_concepts"
        ][0]["marks"] = -10

        with self.assertRaises(ValueError):
            from src.learning.learning_activity_generator import (
                validate_learning_activity
            )

            validate_learning_activity(activity)

    def test_decimal_marks_rejected(self):
        activity = make_activity()

        activity["practice_questions"][0][
            "essential_concepts"
        ][0]["marks"] = 80.5

        with self.assertRaises(ValueError):
            from src.learning.learning_activity_generator import (
                validate_learning_activity
            )

            validate_learning_activity(activity)

    def test_rubric_total_other_than_100_rejected(self):
        activity = make_activity()

        activity["practice_questions"][0][
            "essential_concepts"
        ][0]["marks"] = 79

        with self.assertRaises(ValueError):
            from src.learning.learning_activity_generator import (
                validate_learning_activity
            )

            validate_learning_activity(activity)

    def test_valid_deterministic_80_20_distribution(self):
        activity = parse_learning_response(
            json.dumps(make_activity())
        )

        question = activity["practice_questions"][0]

        essential_total = sum(
            item["marks"]
            for item in question["essential_concepts"]
        )

        optional_total = sum(
            item["marks"]
            for item in question["optional_concepts"]
        )

        self.assertEqual(essential_total, 80)
        self.assertEqual(optional_total, 20)
        self.assertEqual(essential_total + optional_total, 100)


    def test_duplicate_json_properties_rejected(self):
        duplicate_json = """
        {
            "title": "First title",
            "title": "Second title"
        }
        """

        with self.assertRaises(ValueError):
            parse_learning_response(duplicate_json)

    def test_empty_evidence_rejected(self):
        activity = make_activity()

        activity["practice_questions"][0][
            "essential_concepts"
        ][0]["required_evidence"] = []

        with self.assertRaises(ValueError):
            parse_learning_response(
                json.dumps(activity)
            )

    def test_duplicate_concepts_across_categories_rejected(self):
        activity = make_activity()

        activity["practice_questions"][0][
            "optional_concepts"
        ][0]["concept"] = "essential concept 1"

        with self.assertRaises(ValueError):
            parse_learning_response(
                json.dumps(activity)
            )

    def test_duplicate_evidence_across_categories_rejected(self):
        activity = make_activity()

        activity["practice_questions"][0][
            "optional_concepts"
        ][0]["required_evidence"] = [
            "essential evidence 1"
        ]

        with self.assertRaises(ValueError):
            parse_learning_response(
                json.dumps(activity)
            )


# --------------------------------------------------
# REPOSITORY TESTS
# --------------------------------------------------

class LearningActivityRepositoryTests(unittest.TestCase):

    def test_valid_v6_rubric_accepted(self):
        question = make_repository_question(
            [
                make_repository_criterion(
                    "Essential concept",
                    ["Essential evidence"],
                    ["Incorrect claim"],
                    80
                )
            ],
            [
                make_repository_criterion(
                    "Optional concept",
                    ["Optional evidence"],
                    [],
                    20
                )
            ]
        )

        validate_structured_practice_question(
            question,
            1
        )

    def test_duplicate_concept_across_categories_rejected(self):
        question = make_repository_question(
            [
                make_repository_criterion(
                    "Concept A",
                    ["Evidence A"],
                    marks=50
                )
            ],
            [
                make_repository_criterion(
                    " concept a ",
                    ["Evidence B"],
                    marks=50
                )
            ]
        )

        with self.assertRaises(ValueError):
            validate_structured_practice_question(
                question,
                1
            )

    def test_duplicate_evidence_across_categories_rejected(self):
        question = make_repository_question(
            [
                make_repository_criterion(
                    "Concept A",
                    ["Evidence A"],
                    marks=50
                )
            ],
            [
                make_repository_criterion(
                    "Concept B",
                    [" evidence a "],
                    marks=50
                )
            ]
        )

        with self.assertRaises(ValueError):
            validate_structured_practice_question(
                question,
                1
            )

    def test_duplicate_exclusions_rejected(self):
        question = make_repository_question(
            [
                make_repository_criterion(
                    "Concept A",
                    ["Evidence A"],
                    [
                        "Incorrect claim",
                        " incorrect claim "
                    ],
                    100
                )
            ],
            []
        )

        with self.assertRaises(ValueError):
            validate_structured_practice_question(
                question,
                1
            )

    def test_legacy_rubric_compatibility(self):
        question = make_repository_question(
            [
                {
                    "concept": "Legacy concept",
                    "marks": 100
                }
            ],
            []
        )

        validate_structured_practice_question(
            question,
            1
        )


# --------------------------------------------------
# EVALUATOR RUBRIC RETRIEVAL TESTS
# --------------------------------------------------

class LearningActivityEvaluatorTests(unittest.TestCase):

    def make_v6_question(self):
        return make_repository_question(
            [
                make_repository_criterion(
                    "Essential concept",
                    [
                        "Essential evidence one",
                        "Essential evidence two"
                    ],
                    ["Incorrect claim"],
                    80
                )
            ],
            [
                make_repository_criterion(
                    "Optional concept",
                    ["Optional evidence"],
                    [],
                    20
                )
            ]
        )

    def test_valid_v6_rubric_parsed_by_evaluator(self):
        question = self.make_v6_question()

        attempt = make_evaluator_attempt(question)

        rubric = get_stored_practice_rubric(attempt)

        self.assertIsInstance(rubric, dict)

        self.assertEqual(
            rubric["question"],
            "Explain the topic."
        )

        self.assertEqual(
            len(rubric["criteria"]),
            2
        )

        self.assertEqual(
            sum(
                criterion["maximum_marks"]
                for criterion in rubric["criteria"]
            ),
            100
        )

    def test_v6_criterion_fields_preserved(self):
        question = self.make_v6_question()

        attempt = make_evaluator_attempt(question)

        rubric = get_stored_practice_rubric(attempt)

        essential = rubric["criteria"][0]

        self.assertEqual(
            essential["criterion_version"],
            "V6"
        )

        self.assertEqual(
            essential["required_evidence"],
            [
                "Essential evidence one",
                "Essential evidence two"
            ]
        )

        self.assertEqual(
            essential["excludes"],
            ["Incorrect claim"]
        )

        self.assertEqual(
            essential["maximum_marks"],
            80
        )

    def test_legacy_rubric_parsed_by_evaluator(self):
        question = make_repository_question(
            [
                {
                    "concept": "Legacy concept",
                    "marks": 100
                }
            ],
            []
        )

        attempt = make_evaluator_attempt(question)

        rubric = get_stored_practice_rubric(attempt)

        self.assertEqual(
            len(rubric["criteria"]),
            1
        )

        criterion = rubric["criteria"][0]

        self.assertEqual(
            criterion["criterion_version"],
            "Legacy"
        )

        self.assertEqual(
            criterion["concept"],
            "Legacy concept"
        )

        self.assertEqual(
            criterion["maximum_marks"],
            100
        )

    def test_mixed_legacy_and_v6_criteria_parsed(self):
        question = make_repository_question(
            [
                {
                    "concept": "Legacy concept",
                    "marks": 50
                },
                make_repository_criterion(
                    "V6 concept",
                    ["V6 evidence"],
                    [],
                    50
                )
            ],
            []
        )

        attempt = make_evaluator_attempt(question)

        rubric = get_stored_practice_rubric(attempt)

        self.assertEqual(
            [
                criterion["criterion_version"]
                for criterion in rubric["criteria"]
            ],
            ["Legacy", "V6"]
        )

        self.assertEqual(
            sum(
                criterion["maximum_marks"]
                for criterion in rubric["criteria"]
            ),
            100
        )

    def test_question_mismatch_rejected(self):
        question = self.make_v6_question()

        attempt = make_evaluator_attempt(
            question,
            question_text="A different submitted question."
        )

        with self.assertRaises(ValueError):
            get_stored_practice_rubric(attempt)

    def test_invalid_question_index_rejected(self):
        question = self.make_v6_question()

        attempt = make_evaluator_attempt(
            question,
            question_index=0
        )

        with self.assertRaises(ValueError):
            get_stored_practice_rubric(attempt)


# --------------------------------------------------
# JSON RESPONSE PARSER TESTS
# --------------------------------------------------

class JsonResponseParserTests(unittest.TestCase):

    def test_valid_json_parsed(self):
        result = parse_json_response(
            '{"status": "valid"}'
        )

        self.assertEqual(
            result,
            {"status": "valid"}
        )

    def test_empty_response_rejected(self):
        with self.assertRaises(ValueError):
            parse_json_response("")

    def test_whitespace_response_rejected(self):
        with self.assertRaises(ValueError):
            parse_json_response("   ")

    def test_non_string_response_rejected(self):
        with self.assertRaises(ValueError):
            parse_json_response(None)

    def test_invalid_json_rejected(self):
        with self.assertRaises(ValueError):
            parse_json_response(
                '{"status": invalid}'
            )

    def test_duplicate_json_properties_rejected(self):
        with self.assertRaises(ValueError):
            parse_json_response(
                '{"score": 50, "score": 90}'
            )

    def test_markdown_code_fence_supported(self):
        response = """```json
{
    "status": "valid"
}
```"""

        result = parse_json_response(response)

        self.assertEqual(
            result["status"],
            "valid"
        )


# --------------------------------------------------
# EXACT EVIDENCE QUOTATION TESTS
# --------------------------------------------------

class ExactEvidenceQuoteTests(unittest.TestCase):

    def setUp(self):
        self.answer = (
            "An index improves lookup speed "
            "and reduces full table scanning."
        )

    def test_positive_result_with_exact_quote_accepted(self):
        result = validate_exact_quote(
            self.answer,
            "An index improves lookup speed",
            True,
            "Test criterion"
        )

        self.assertTrue(result)

    def test_negative_result_with_empty_quote_accepted(self):
        result = validate_exact_quote(
            self.answer,
            "",
            False,
            "Test criterion"
        )

        self.assertTrue(result)

    def test_positive_result_without_quote_rejected(self):
        with self.assertRaises(ValueError):
            validate_exact_quote(
                self.answer,
                "",
                True,
                "Test criterion"
            )

    def test_positive_result_with_nonexistent_quote_rejected(self):
        with self.assertRaises(ValueError):
            validate_exact_quote(
                self.answer,
                "Indexes always improve every operation",
                True,
                "Test criterion"
            )

    def test_negative_result_with_nonempty_quote_rejected(self):
        with self.assertRaises(ValueError):
            validate_exact_quote(
                self.answer,
                "An index improves lookup speed",
                False,
                "Test criterion"
            )

    def test_non_string_quote_rejected(self):
        with self.assertRaises(ValueError):
            validate_exact_quote(
                self.answer,
                None,
                True,
                "Test criterion"
            )

    def test_non_boolean_result_rejected(self):
        with self.assertRaises(ValueError):
            validate_exact_quote(
                self.answer,
                "An index improves lookup speed",
                1,
                "Test criterion"
            )

    def test_non_string_employee_answer_rejected(self):
        with self.assertRaises(ValueError):
            validate_exact_quote(
                None,
                "Some evidence",
                True,
                "Test criterion"
            )


# --------------------------------------------------
# V6 REQUIREMENT RESULT TESTS
# --------------------------------------------------

class V6RequirementResultTests(unittest.TestCase):

    def setUp(self):
        self.answer = (
            "An index improves lookup speed "
            "and reduces full table scanning."
        )

    def test_positive_requirement_accepted(self):
        result = parse_v6_requirement_result(
            make_requirement_result(
                1,
                True,
                "An index improves lookup speed."
            ),
            1,
            "An index improves lookup speed."
        )

        self.assertTrue(result["demonstrated"])
        self.assertTrue(result["quote_present"])

    def test_negative_requirement_accepted(self):
        result = parse_v6_requirement_result(
            make_requirement_result(
                1,
                False,
                ""
            ),
            1,
            self.answer
        )

        self.assertFalse(result["demonstrated"])
        self.assertFalse(result["quote_present"])

    def test_wrong_requirement_index_rejected(self):
        with self.assertRaises(ValueError):
            parse_v6_requirement_result(
                make_requirement_result(index=2),
                1,
                self.answer
            )

    def test_boolean_requirement_index_rejected(self):
        with self.assertRaises(ValueError):
            parse_v6_requirement_result(
                make_requirement_result(index=True),
                1,
                self.answer
            )

    def test_non_boolean_demonstrated_rejected(self):
        item = make_requirement_result()
        item["demonstrated"] = "true"

        with self.assertRaises(ValueError):
            parse_v6_requirement_result(
                item,
                1,
                self.answer
            )

    def test_unexpected_requirement_field_rejected(self):
        item = make_requirement_result()
        item["extra"] = "unexpected"

        with self.assertRaises(ValueError):
            parse_v6_requirement_result(
                item,
                1,
                self.answer
            )

    def test_missing_requirement_field_rejected(self):
        item = make_requirement_result()
        del item["reason"]

        with self.assertRaises(ValueError):
            parse_v6_requirement_result(
                item,
                1,
                self.answer
            )

    def test_empty_requirement_reason_rejected(self):
        item = make_requirement_result(reason="   ")

        with self.assertRaises(ValueError):
            parse_v6_requirement_result(
                item,
                1,
                self.answer
            )

    def test_positive_requirement_with_invalid_quote_rejected(self):
        item = make_requirement_result(
            quote="This sentence is not in the answer."
        )

        with self.assertRaises(ValueError):
            parse_v6_requirement_result(
                item,
                1,
                self.answer
            )


# --------------------------------------------------
# V6 EXCLUSION RESULT TESTS
# --------------------------------------------------

class V6ExclusionResultTests(unittest.TestCase):

    def setUp(self):
        self.answer = (
            "Indexes always improve every operation."
        )

    def test_applicable_exclusion_with_exact_quote_accepted(self):
        result = parse_v6_exclusion_result(
            make_exclusion_result(
                1,
                True,
                "Indexes always improve every operation."
            ),
            1,
            self.answer
        )

        self.assertTrue(result["applies"])
        self.assertTrue(result["quote_present"])

    def test_non_applicable_exclusion_with_empty_quote_accepted(self):
        result = parse_v6_exclusion_result(
            make_exclusion_result(
                1,
                False,
                ""
            ),
            1,
            self.answer
        )

        self.assertFalse(result["applies"])
        self.assertFalse(result["quote_present"])

    def test_wrong_exclusion_index_rejected(self):
        with self.assertRaises(ValueError):
            parse_v6_exclusion_result(
                make_exclusion_result(index=2),
                1,
                self.answer
            )

    def test_boolean_exclusion_index_rejected(self):
        with self.assertRaises(ValueError):
            parse_v6_exclusion_result(
                make_exclusion_result(index=True),
                1,
                self.answer
            )

    def test_non_boolean_applies_rejected(self):
        item = make_exclusion_result()
        item["applies"] = "false"

        with self.assertRaises(ValueError):
            parse_v6_exclusion_result(
                item,
                1,
                self.answer
            )

    def test_unexpected_exclusion_field_rejected(self):
        item = make_exclusion_result()
        item["extra"] = "unexpected"

        with self.assertRaises(ValueError):
            parse_v6_exclusion_result(
                item,
                1,
                self.answer
            )

    def test_empty_exclusion_reason_rejected(self):
        item = make_exclusion_result(reason="")

        with self.assertRaises(ValueError):
            parse_v6_exclusion_result(
                item,
                1,
                self.answer
            )

    def test_applicable_exclusion_without_quote_rejected(self):
        item = make_exclusion_result(
            applies=True,
            quote=""
        )

        with self.assertRaises(ValueError):
            parse_v6_exclusion_result(
                item,
                1,
                self.answer
            )


# --------------------------------------------------
# V6 CRITERION DECISION TESTS
# --------------------------------------------------

class V6CriterionDecisionTests(unittest.TestCase):

    def setUp(self):
        self.criterion = make_v6_criterion()

        self.answer = (
            "An index improves lookup speed. "
            "It reduces full table scanning."
        )

    def test_all_requirements_met_without_exclusion(self):
        response = make_v6_response()

        result = parse_v6_criterion_response(
            json.dumps(response),
            self.criterion,
            self.answer
        )

        self.assertTrue(result["all_requirements_met"])
        self.assertFalse(result["any_exclusion_applies"])
        self.assertTrue(result["demonstrated"])

    def test_missing_requirement_causes_negative_decision(self):
        requirements = [
            make_requirement_result(
                1,
                True,
                "An index improves lookup speed."
            ),
            make_requirement_result(
                2,
                False,
                ""
            )
        ]

        response = make_v6_response(
            requirement_results=requirements
        )

        result = parse_v6_criterion_response(
            json.dumps(response),
            self.criterion,
            self.answer
        )

        self.assertFalse(result["all_requirements_met"])
        self.assertFalse(result["demonstrated"])

    def test_applicable_exclusion_causes_negative_decision(self):
        exclusions = [
            make_exclusion_result(
                1,
                True,
                "Indexes always improve every operation."
            )
        ]

        response = make_v6_response(
            exclusion_results=exclusions
        )

        answer = (
            self.answer
            + " Indexes always improve every operation."
        )

        result = parse_v6_criterion_response(
            json.dumps(response),
            self.criterion,
            answer
        )

        self.assertTrue(result["all_requirements_met"])
        self.assertTrue(result["any_exclusion_applies"])
        self.assertFalse(result["demonstrated"])

    def test_missing_requirement_and_applicable_exclusion(self):
        requirements = [
            make_requirement_result(
                1,
                True,
                "An index improves lookup speed."
            ),
            make_requirement_result(
                2,
                False,
                ""
            )
        ]

        exclusions = [
            make_exclusion_result(
                1,
                True,
                "Indexes always improve every operation."
            )
        ]

        response = make_v6_response(
            requirement_results=requirements,
            exclusion_results=exclusions
        )

        answer = (
            self.answer
            + " Indexes always improve every operation."
        )

        result = parse_v6_criterion_response(
            json.dumps(response),
            self.criterion,
            answer
        )

        self.assertFalse(result["all_requirements_met"])
        self.assertTrue(result["any_exclusion_applies"])
        self.assertFalse(result["demonstrated"])

    def test_wrong_criterion_id_rejected(self):
        response = make_v6_response(
            criterion_id="C2"
        )

        with self.assertRaises(ValueError):
            parse_v6_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )

    def test_missing_requirement_result_rejected(self):
        response = make_v6_response(
            requirement_results=[
                make_requirement_result(
                    1,
                    True,
                    "An index improves lookup speed."
                )
            ]
        )

        with self.assertRaises(ValueError):
            parse_v6_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )

    def test_extra_requirement_result_rejected(self):
        response = make_v6_response(
            requirement_results=[
                make_requirement_result(
                    1,
                    True,
                    "An index improves lookup speed."
                ),
                make_requirement_result(
                    2,
                    True,
                    "It reduces full table scanning."
                ),
                make_requirement_result(
                    3,
                    True,
                    "An extra result."
                )
            ]
        )

        with self.assertRaises(ValueError):
            parse_v6_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )

    def test_missing_exclusion_result_rejected(self):
        response = make_v6_response(
            exclusion_results=[]
        )

        with self.assertRaises(ValueError):
            parse_v6_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )

    def test_empty_overall_reason_rejected(self):
        response = make_v6_response(
            reason="   "
        )

        with self.assertRaises(ValueError):
            parse_v6_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )

    def test_unexpected_top_level_field_rejected(self):
        response = make_v6_response()
        response["extra"] = "unexpected"

        with self.assertRaises(ValueError):
            parse_v6_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )

    def test_non_object_response_rejected(self):
        with self.assertRaises(ValueError):
            parse_v6_criterion_response(
                json.dumps(["not", "an", "object"]),
                self.criterion,
                self.answer
            )


# --------------------------------------------------
# LEGACY CRITERION PARSER TESTS
# --------------------------------------------------

class LegacyCriterionParserTests(unittest.TestCase):

    def setUp(self):
        self.criterion = {
            "criterion_id": "LEGACY_C1"
        }

        self.answer = (
            "A database index improves lookup speed."
        )

    def test_positive_legacy_criterion_accepted(self):
        response = {
            "criterion_id": "LEGACY_C1",
            "demonstrated": True,
            "evidence_quote": "A database index improves lookup speed.",
            "reason": "The answer explains the concept."
        }

        result = parse_legacy_criterion_response(
            json.dumps(response),
            self.criterion,
            self.answer
        )

        self.assertTrue(result["demonstrated"])

    def test_negative_legacy_criterion_accepted(self):
        response = {
            "criterion_id": "LEGACY_C1",
            "demonstrated": False,
            "evidence_quote": "",
            "reason": "The answer does not demonstrate the concept."
        }

        result = parse_legacy_criterion_response(
            json.dumps(response),
            self.criterion,
            self.answer
        )

        self.assertFalse(result["demonstrated"])

    def test_wrong_legacy_criterion_id_rejected(self):
        response = {
            "criterion_id": "WRONG_ID",
            "demonstrated": True,
            "evidence_quote": "A database index improves lookup speed.",
            "reason": "Reason."
        }

        with self.assertRaises(ValueError):
            parse_legacy_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )

    def test_invalid_legacy_evidence_quote_rejected(self):
        response = {
            "criterion_id": "LEGACY_C1",
            "demonstrated": True,
            "evidence_quote": "This text does not exist.",
            "reason": "Reason."
        }

        with self.assertRaises(ValueError):
            parse_legacy_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )

    def test_non_boolean_legacy_decision_rejected(self):
        response = {
            "criterion_id": "LEGACY_C1",
            "demonstrated": "yes",
            "evidence_quote": "A database index improves lookup speed.",
            "reason": "Reason."
        }

        with self.assertRaises(ValueError):
            parse_legacy_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )

    def test_empty_legacy_reason_rejected(self):
        response = {
            "criterion_id": "LEGACY_C1",
            "demonstrated": False,
            "evidence_quote": "",
            "reason": ""
        }

        with self.assertRaises(ValueError):
            parse_legacy_criterion_response(
                json.dumps(response),
                self.criterion,
                self.answer
            )


# --------------------------------------------------
# LEGACY OVERALL EVALUATION PARSER TESTS
# --------------------------------------------------

class LegacyEvaluationParserTests(unittest.TestCase):

    def test_valid_legacy_evaluation_accepted(self):
        result = parse_legacy_evaluation_response(
            json.dumps(make_legacy_evaluation())
        )

        self.assertEqual(result["score"], 85.0)

        self.assertEqual(
            result["evaluation_type"],
            "General - Legacy"
        )

    def test_zero_score_accepted(self):
        evaluation = make_legacy_evaluation()
        evaluation["score"] = 0

        result = parse_legacy_evaluation_response(
            json.dumps(evaluation)
        )

        self.assertEqual(result["score"], 0.0)

    def test_hundred_score_accepted(self):
        evaluation = make_legacy_evaluation()
        evaluation["score"] = 100

        result = parse_legacy_evaluation_response(
            json.dumps(evaluation)
        )

        self.assertEqual(result["score"], 100.0)

    def test_boolean_score_rejected(self):
        evaluation = make_legacy_evaluation()
        evaluation["score"] = True

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )

    def test_score_above_100_rejected(self):
        evaluation = make_legacy_evaluation()
        evaluation["score"] = 101

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )

    def test_negative_score_rejected(self):
        evaluation = make_legacy_evaluation()
        evaluation["score"] = -1

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )

    def test_missing_evaluation_field_rejected(self):
        evaluation = make_legacy_evaluation()
        del evaluation["reasoning"]

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )

    def test_unexpected_evaluation_field_rejected(self):
        evaluation = make_legacy_evaluation()
        evaluation["extra"] = "unexpected"

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )

    def test_non_list_strengths_rejected(self):
        evaluation = make_legacy_evaluation()
        evaluation["strengths"] = "Good work."

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )

    def test_empty_strength_item_rejected(self):
        evaluation = make_legacy_evaluation()
        evaluation["strengths"] = [""]

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )

    def test_empty_area_to_improve_item_rejected(self):
        evaluation = make_legacy_evaluation()
        evaluation["areas_to_improve"] = ["   "]

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )

    def test_empty_feedback_rejected(self):
        evaluation = make_legacy_evaluation()
        evaluation["feedback"] = ""

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )

    def test_empty_reasoning_rejected(self):
        evaluation = make_legacy_evaluation()
        evaluation["reasoning"] = "   "

        with self.assertRaises(ValueError):
            parse_legacy_evaluation_response(
                json.dumps(evaluation)
            )


# --------------------------------------------------
# TEST RUNNER
# --------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
