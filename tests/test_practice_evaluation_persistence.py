
import json
import sqlite3

import pytest

import src.learning.practice_evaluator as evaluator


# ---------------------------------------------------------
# TEST DATABASE
# ---------------------------------------------------------

@pytest.fixture
def temporary_database(tmp_path, monkeypatch):
    """
    Creates an isolated SQLite database for each test.

    The real WorkMate database is never accessed.
    """

    database_path = tmp_path / "test_workmate.db"

    def temporary_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    monkeypatch.setattr(
        evaluator,
        "get_connection",
        temporary_connection
    )

    connection = temporary_connection()

    connection.execute("""
        CREATE TABLE practice_attempts (
            attempt_id INTEGER PRIMARY KEY,
            employee_id INTEGER NOT NULL,
            evaluation_status TEXT NOT NULL DEFAULT 'Pending'
                CHECK (
                    evaluation_status IN ('Pending', 'Evaluated')
                ),
            score REAL,
            feedback TEXT,
            evaluated_at TEXT,
            CHECK (
                score IS NULL
                OR (score >= 0 AND score <= 100)
            )
        )
    """)

    connection.execute("""
        INSERT INTO practice_attempts (
            attempt_id,
            employee_id,
            evaluation_status
        )
        VALUES
            (1, 101, 'Pending'),
            (2, 202, 'Pending')
    """)

    connection.commit()
    connection.close()

    return {
        "path": database_path,
        "connect": temporary_connection
    }


# ---------------------------------------------------------
# TEST EVALUATION DATA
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
    criterion_scores = [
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
            "reason": "The answer demonstrates the concept.",
            "evidence_validated": True,
            "semantic_assessment": "AI evaluated",
            "marking_method": "Python"
        }
    ]

    return {
        "score": 100.0,
        "criterion_scores": criterion_scores,
        "strengths": [
            "Python variables: demonstrated."
        ],
        "areas_to_improve": [
            "Continue practising."
        ],
        "feedback": "All criteria were demonstrated.",
        "reasoning": "Marks were calculated by Python.",
        "evaluation_type": "V6 Evidence Requirement Evaluator"
    }


# ---------------------------------------------------------
# DATABASE HELPER
# ---------------------------------------------------------

def get_attempt(database, attempt_id):
    db = database["connect"]()

    try:
        return db.execute(
            """
            SELECT *
            FROM practice_attempts
            WHERE attempt_id = ?
            """,
            (attempt_id,)
        ).fetchone()

    finally:
        db.close()


def assert_attempt_remains_pending(database, attempt_id=1):
    row = get_attempt(database, attempt_id)

    assert row["evaluation_status"] == "Pending"
    assert row["score"] is None
    assert row["feedback"] is None
    assert row["evaluated_at"] is None


# ---------------------------------------------------------
# TEST 1: VALID LEGACY EVALUATION
# ---------------------------------------------------------

def test_valid_legacy_evaluation_is_saved(
    temporary_database
):
    evaluation = make_legacy_evaluation()

    evaluator.save_practice_evaluation(
        attempt_id=1,
        employee_id=101,
        evaluation=evaluation
    )

    row = get_attempt(temporary_database, 1)

    assert row["evaluation_status"] == "Evaluated"
    assert row["score"] == 85.0
    assert row["feedback"] is not None
    assert row["evaluated_at"] is not None

    feedback = json.loads(row["feedback"])

    assert feedback["strengths"] == evaluation["strengths"]
    assert feedback["areas_to_improve"] == evaluation["areas_to_improve"]
    assert feedback["feedback"] == evaluation["feedback"]
    assert feedback["reasoning"] == evaluation["reasoning"]
    assert feedback["evaluation_type"] == "General - Legacy"

    assert "criterion_scores" not in feedback


# ---------------------------------------------------------
# TEST 2: VALID V6 EVALUATION
# ---------------------------------------------------------

def test_valid_v6_evaluation_is_saved_with_criteria(
    temporary_database
):
    evaluation = make_v6_evaluation()

    evaluator.save_practice_evaluation(
        attempt_id=1,
        employee_id=101,
        evaluation=evaluation
    )

    row = get_attempt(temporary_database, 1)

    assert row["evaluation_status"] == "Evaluated"
    assert row["score"] == 100.0

    feedback = json.loads(row["feedback"])

    assert feedback["evaluation_type"] == (
        "V6 Evidence Requirement Evaluator"
    )

    assert feedback["criterion_scores"] == (
        evaluation["criterion_scores"]
    )


# ---------------------------------------------------------
# TEST 3: INVALID SCORES
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_score",
    [
        True,
        False,
        -1,
        101,
        "85",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        pytest.param(10**10000, id="extremely-large-integer")
    ]
)
def test_invalid_scores_are_rejected(
    temporary_database,
    invalid_score
):
    evaluation = make_legacy_evaluation()
    evaluation["score"] = invalid_score

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 4: ZERO AND HUNDRED SCORES
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "valid_score",
    [0, 100]
)
def test_boundary_scores_are_accepted(
    temporary_database,
    valid_score
):
    evaluation = make_legacy_evaluation()
    evaluation["score"] = valid_score

    evaluator.save_practice_evaluation(
        attempt_id=1,
        employee_id=101,
        evaluation=evaluation
    )

    row = get_attempt(temporary_database, 1)

    assert row["evaluation_status"] == "Evaluated"
    assert row["score"] == valid_score


# ---------------------------------------------------------
# TEST 5: EMPLOYEE OWNERSHIP
# ---------------------------------------------------------

def test_employee_cannot_update_another_employees_attempt(
    temporary_database
):
    evaluation = make_legacy_evaluation()

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=202,
            evaluation=evaluation
        )

    row = get_attempt(temporary_database, 1)

    assert row["employee_id"] == 101
    assert row["evaluation_status"] == "Pending"
    assert row["score"] is None


# ---------------------------------------------------------
# TEST 6: ALREADY EVALUATED ATTEMPT
# ---------------------------------------------------------

def test_already_evaluated_attempt_cannot_be_overwritten(
    temporary_database
):
    first_evaluation = make_legacy_evaluation()

    evaluator.save_practice_evaluation(
        attempt_id=1,
        employee_id=101,
        evaluation=first_evaluation
    )

    original_row = get_attempt(temporary_database, 1)

    second_evaluation = make_legacy_evaluation()
    second_evaluation["score"] = 40.0
    second_evaluation["feedback"] = "Replacement evaluation."

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=second_evaluation
        )

    updated_row = get_attempt(temporary_database, 1)

    assert updated_row["evaluation_status"] == "Evaluated"
    assert updated_row["score"] == original_row["score"]
    assert updated_row["feedback"] == original_row["feedback"]
    assert updated_row["evaluated_at"] == original_row["evaluated_at"]


# ---------------------------------------------------------
# TEST 7: NONEXISTENT ATTEMPT
# ---------------------------------------------------------

def test_nonexistent_attempt_cannot_be_updated(
    temporary_database
):
    evaluation = make_legacy_evaluation()

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=999,
            employee_id=101,
            evaluation=evaluation
        )


# ---------------------------------------------------------
# TEST 8: DATABASE FAILURE ROLLS BACK
# ---------------------------------------------------------

def test_database_failure_rolls_back_update(
    temporary_database
):
    connection = temporary_database["connect"]()

    try:
        connection.execute("""
            CREATE TRIGGER reject_evaluation_update
            BEFORE UPDATE ON practice_attempts
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Synthetic database failure'
                );
            END;
        """)

        connection.commit()

    finally:
        connection.close()

    evaluation = make_legacy_evaluation()

    with pytest.raises(sqlite3.IntegrityError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 9: INVALID ATTEMPT IDENTIFIERS
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_id",
    [
        True,
        False,
        0,
        -1,
        1.5,
        "1",
        None
    ]
)
def test_invalid_attempt_id_is_rejected(
    temporary_database,
    invalid_id
):
    evaluation = make_legacy_evaluation()

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=invalid_id,
            employee_id=101,
            evaluation=evaluation
        )


# ---------------------------------------------------------
# TEST 10: INVALID EMPLOYEE IDENTIFIERS
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_id",
    [
        True,
        False,
        0,
        -1,
        1.5,
        "101",
        None
    ]
)
def test_invalid_employee_id_is_rejected(
    temporary_database,
    invalid_id
):
    evaluation = make_legacy_evaluation()

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=invalid_id,
            evaluation=evaluation
        )


# =========================================================
# ADDITIONAL EVALUATION INPUT VALIDATION TESTS
# =========================================================


# ---------------------------------------------------------
# TEST 11: EVALUATION MUST BE A DICTIONARY
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_evaluation",
    [
        None,
        [],
        "invalid evaluation",
        85,
        True
    ]
)
def test_non_dictionary_evaluation_is_rejected(
    temporary_database,
    invalid_evaluation
):
    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=invalid_evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 12: REQUIRED TOP-LEVEL FIELDS
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "missing_field",
    [
        "strengths",
        "areas_to_improve",
        "feedback",
        "reasoning"
    ]
)
def test_missing_required_evaluation_field_is_rejected(
    temporary_database,
    missing_field
):
    evaluation = make_legacy_evaluation()
    del evaluation[missing_field]

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 13: STRENGTHS MUST BE A LIST
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_strengths",
    [
        "Excellent",
        None,
        123,
        {},
        True
    ]
)
def test_invalid_strengths_type_is_rejected(
    temporary_database,
    invalid_strengths
):
    evaluation = make_legacy_evaluation()
    evaluation["strengths"] = invalid_strengths

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 14: AREAS TO IMPROVE MUST BE A LIST
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_areas",
    [
        "Practise more",
        None,
        123,
        {},
        True
    ]
)
def test_invalid_areas_to_improve_type_is_rejected(
    temporary_database,
    invalid_areas
):
    evaluation = make_legacy_evaluation()
    evaluation["areas_to_improve"] = invalid_areas

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 15: LIST ITEMS MUST BE NONEMPTY STRINGS
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "field_name",
    [
        "strengths",
        "areas_to_improve"
    ]
)
@pytest.mark.parametrize(
    "invalid_items",
    [
        ["Valid text", 123],
        ["Valid text", None],
        ["Valid text", ""],
        ["Valid text", "   "],
        ["Valid text", True]
    ]
)
def test_invalid_feedback_list_items_are_rejected(
    temporary_database,
    field_name,
    invalid_items
):
    evaluation = make_legacy_evaluation()
    evaluation[field_name] = invalid_items

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 16: FEEDBACK AND REASONING MUST BE NONEMPTY STRINGS
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "field_name",
    [
        "feedback",
        "reasoning"
    ]
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        123,
        True,
        [],
        {},
        "",
        "   "
    ]
)
def test_invalid_feedback_text_is_rejected(
    temporary_database,
    field_name,
    invalid_value
):
    evaluation = make_legacy_evaluation()
    evaluation[field_name] = invalid_value

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 17: EVALUATION TYPE
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_type",
    [
        None,
        123,
        True,
        [],
        {},
        "",
        "   "
    ]
)
def test_invalid_evaluation_type_is_rejected(
    temporary_database,
    invalid_type
):
    evaluation = make_legacy_evaluation()
    evaluation["evaluation_type"] = invalid_type

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


def test_missing_evaluation_type_uses_legacy_default(
    temporary_database
):
    evaluation = make_legacy_evaluation()
    del evaluation["evaluation_type"]

    evaluator.save_practice_evaluation(
        attempt_id=1,
        employee_id=101,
        evaluation=evaluation
    )

    row = get_attempt(temporary_database, 1)
    feedback = json.loads(row["feedback"])

    assert feedback["evaluation_type"] == "General"


# ---------------------------------------------------------
# TEST 18: CRITERION SCORES MUST BE A LIST
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_criteria",
    [
        "invalid",
        None,
        123,
        {},
        True
    ]
)
def test_invalid_criterion_scores_type_is_rejected(
    temporary_database,
    invalid_criteria
):
    evaluation = make_v6_evaluation()
    evaluation["criterion_scores"] = invalid_criteria

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


def test_empty_criterion_scores_are_rejected(
    temporary_database
):
    evaluation = make_v6_evaluation()
    evaluation["criterion_scores"] = []

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 19: CRITERION ENTRIES MUST BE DICTIONARIES
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_criterion",
    [
        "invalid",
        None,
        123,
        [],
        True
    ]
)
def test_non_dictionary_criterion_is_rejected(
    temporary_database,
    invalid_criterion
):
    evaluation = make_v6_evaluation()
    evaluation["criterion_scores"] = [invalid_criterion]

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 20: CRITERION MARK VALUES
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "field_name, invalid_value",
    [
        ("maximum_marks", True),
        ("maximum_marks", 0),
        ("maximum_marks", -1),
        ("maximum_marks", 100.5),
        ("maximum_marks", "100"),
        ("awarded_marks", True),
        ("awarded_marks", -1),
        ("awarded_marks", 101),
        ("awarded_marks", 100.5),
        ("awarded_marks", "100")
    ]
)
def test_invalid_criterion_marks_are_rejected(
    temporary_database,
    field_name,
    invalid_value
):
    evaluation = make_v6_evaluation()
    evaluation["criterion_scores"][0][field_name] = invalid_value

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 21: DEMONSTRATED MUST BE BOOLEAN
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_value",
    [
        "yes",
        "no",
        1,
        0,
        None,
        []
    ]
)
def test_non_boolean_criterion_decision_is_rejected(
    temporary_database,
    invalid_value
):
    evaluation = make_v6_evaluation()
    evaluation["criterion_scores"][0]["demonstrated"] = (
        invalid_value
    )

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 22: AWARDED MARKS MUST MATCH DEMONSTRATED STATUS
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "demonstrated, awarded_marks",
    [
        (True, 0),
        (False, 100),
        (True, 50),
        (False, 10)
    ]
)
def test_criterion_marks_must_match_demonstrated_status(
    temporary_database,
    demonstrated,
    awarded_marks
):
    evaluation = make_v6_evaluation()

    criterion = evaluation["criterion_scores"][0]
    criterion["demonstrated"] = demonstrated
    criterion["awarded_marks"] = awarded_marks

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 23: TOTAL POSSIBLE MARKS MUST EQUAL 100
# ---------------------------------------------------------

def test_criterion_maximum_marks_must_total_100(
    temporary_database
):
    evaluation = make_v6_evaluation()

    evaluation["criterion_scores"][0]["maximum_marks"] = 90
    evaluation["criterion_scores"][0]["awarded_marks"] = 90
    evaluation["score"] = 90

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 24: CRITERION AWARDED MARKS MUST MATCH FINAL SCORE
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "criterion_awarded_marks, final_score",
    [
        (100, 85),
        (50, 100),
        (0, 10)
    ]
)
def test_criterion_awarded_marks_must_match_final_score(
    temporary_database,
    criterion_awarded_marks,
    final_score
):
    evaluation = make_v6_evaluation()

    evaluation["criterion_scores"][0]["awarded_marks"] = (
        criterion_awarded_marks
    )
    evaluation["criterion_scores"][0]["demonstrated"] = (
        criterion_awarded_marks == 100
    )
    evaluation["score"] = final_score

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)


# ---------------------------------------------------------
# TEST 25: CRITERION METADATA MUST BE VALID
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "field_name, invalid_value",
    [
        ("criterion_id", ""),
        ("criterion_id", None),
        ("category", ""),
        ("concept", ""),
        ("criterion_version", ""),
        ("reason", ""),
        ("evidence_validated", "yes"),
        ("requirement_results", "invalid"),
        ("exclusion_results", "invalid")
    ]
)
def test_invalid_criterion_metadata_is_rejected(
    temporary_database,
    field_name,
    invalid_value
):
    evaluation = make_v6_evaluation()
    evaluation["criterion_scores"][0][field_name] = (
        invalid_value
    )

    with pytest.raises(ValueError):
        evaluator.save_practice_evaluation(
            attempt_id=1,
            employee_id=101,
            evaluation=evaluation
        )

    assert_attempt_remains_pending(temporary_database)
