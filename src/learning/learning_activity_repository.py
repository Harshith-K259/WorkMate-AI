
import json
import sys
from pathlib import Path


# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from database.database import get_connection


# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

EXPECTED_PRACTICE_QUESTION_COUNT = 3
EXPECTED_RUBRIC_TOTAL = 100

MAX_EVIDENCE_REQUIREMENTS = 3
MAX_EXCLUSIONS = 4


# --------------------------------------------------
# DATABASE SCHEMA
# --------------------------------------------------

def initialize_learning_activity_tables():
    """
    Create learning activity and practice attempt tables
    only when they do not already exist.

    Existing tables and records are preserved.
    """

    connection = get_connection()

    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS learning_activities (
                activity_id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id INTEGER NOT NULL,
                skill_id INTEGER NOT NULL,
                objective_id INTEGER NOT NULL,
                action_code TEXT NOT NULL,
                title TEXT NOT NULL,
                activity_content TEXT NOT NULL,
                activity_status TEXT NOT NULL DEFAULT 'Active'
                    CHECK (
                        activity_status IN (
                            'Active', 'Completed', 'Archived'
                        )
                    ),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (employee_id)
                    REFERENCES employees(employee_id)
                    ON DELETE RESTRICT,
                FOREIGN KEY (skill_id)
                    REFERENCES skills(skill_id)
                    ON DELETE RESTRICT,
                FOREIGN KEY (objective_id)
                    REFERENCES learning_objectives(objective_id)
                    ON DELETE RESTRICT
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_learning_activities_employee
            ON learning_activities(employee_id)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_learning_activities_objective
            ON learning_activities(objective_id)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_learning_activities_employee_objective
            ON learning_activities(employee_id, objective_id)
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS practice_attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                activity_id INTEGER NOT NULL,
                employee_id INTEGER NOT NULL,
                question_index INTEGER NOT NULL,
                question_text TEXT NOT NULL,
                employee_answer TEXT NOT NULL,
                evaluation_status TEXT NOT NULL DEFAULT 'Pending'
                    CHECK (
                        evaluation_status IN ('Pending', 'Evaluated')
                    ),
                score REAL,
                feedback TEXT,
                attempted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                evaluated_at TEXT,
                FOREIGN KEY (activity_id)
                    REFERENCES learning_activities(activity_id)
                    ON DELETE RESTRICT,
                FOREIGN KEY (employee_id)
                    REFERENCES employees(employee_id)
                    ON DELETE RESTRICT,
                CHECK (question_index >= 1),
                CHECK (
                    score IS NULL
                    OR (score >= 0 AND score <= 100)
                )
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_practice_attempts_activity
            ON practice_attempts(activity_id)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_practice_attempts_employee
            ON practice_attempts(employee_id)
            """
        )

        connection.commit()

        return {
            "status": "success",
            "message": "Learning activity tables are ready."
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def validate_positive_integer(value, field_name):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(
            f"{field_name} must be a positive integer."
        )


def validate_string_list(activity, field, minimum, maximum=None):
    value = activity[field]

    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list.")

    if len(value) < minimum:
        raise ValueError(
            f"{field} must contain at least {minimum} items."
        )

    if maximum is not None and len(value) > maximum:
        raise ValueError(
            f"{field} must contain at most {maximum} items."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in value
    ):
        raise ValueError(
            f"Every item in {field} must be a non-empty string."
        )


def normalize_text(value):
    return " ".join(value.casefold().split())


# --------------------------------------------------
# RUBRIC VALIDATION
# --------------------------------------------------

def validate_rubric_concepts(
    concepts,
    question_number,
    field_name,
    seen_concepts=None,
    seen_evidence=None
):
    """
    Validate rubric criteria.

    Supports:
    1. Legacy: concept + marks
    2. V6: concept + required_evidence + excludes + marks

    Shared tracking sets allow duplicate detection across
    essential and optional criteria.
    """

    if not isinstance(concepts, list):
        raise ValueError(
            f"Question {question_number}: "
            f"{field_name} must be a list."
        )

    if seen_concepts is None:
        seen_concepts = set()

    if seen_evidence is None:
        seen_evidence = set()

    for index, item in enumerate(concepts, start=1):

        label = (
            f"Question {question_number}, "
            f"{field_name} criterion {index}"
        )

        if not isinstance(item, dict):
            raise ValueError(
                f"{label} must be a dictionary."
            )

        concept = item.get("concept")
        marks = item.get("marks")

        if not isinstance(concept, str) or not concept.strip():
            raise ValueError(
                f"{label}: concept cannot be empty."
            )

        if (
            isinstance(marks, bool)
            or not isinstance(marks, int)
            or marks <= 0
            or marks > EXPECTED_RUBRIC_TOTAL
        ):
            raise ValueError(
                f"{label}: marks must be a positive integer."
            )

        # --------------------------------------------------
        # DUPLICATE CONCEPT VALIDATION
        # --------------------------------------------------

        normalized_concept = normalize_text(concept)

        if normalized_concept in seen_concepts:
            raise ValueError(
                f"{label}: duplicate criterion concept."
            )

        seen_concepts.add(normalized_concept)

        # --------------------------------------------------
        # LEGACY CRITERION VALIDATION
        # --------------------------------------------------

        if (
            "required_evidence" not in item
            and "excludes" not in item
        ):
            if set(item.keys()) != {"concept", "marks"}:
                raise ValueError(
                    f"{label}: invalid legacy rubric fields."
                )

            continue

        # --------------------------------------------------
        # V6 CRITERION FIELD VALIDATION
        # --------------------------------------------------

        if set(item.keys()) != {
            "concept",
            "required_evidence",
            "excludes",
            "marks"
        }:
            raise ValueError(
                f"{label}: V6 criteria must contain exactly "
                "concept, required_evidence, excludes and marks."
            )

        evidence = item["required_evidence"]
        excludes = item["excludes"]

        # --------------------------------------------------
        # REQUIRED EVIDENCE VALIDATION
        # --------------------------------------------------

        if not isinstance(evidence, list) or not evidence:
            raise ValueError(
                f"{label}: required_evidence must be a non-empty list."
            )

        if len(evidence) > MAX_EVIDENCE_REQUIREMENTS:
            raise ValueError(
                f"{label}: cannot contain more than "
                f"{MAX_EVIDENCE_REQUIREMENTS} evidence requirements."
            )

        if not all(
            isinstance(value, str) and value.strip()
            for value in evidence
        ):
            raise ValueError(
                f"{label}: evidence entries must be non-empty strings."
            )

        for evidence_item in evidence:

            normalized = normalize_text(evidence_item)

            if normalized in seen_evidence:
                raise ValueError(
                    f"{label}: duplicate evidence requirement."
                )

            seen_evidence.add(normalized)

        # --------------------------------------------------
        # EXCLUSION VALIDATION
        # --------------------------------------------------

        if not isinstance(excludes, list):
            raise ValueError(
                f"{label}: excludes must be a list."
            )

        if len(excludes) > MAX_EXCLUSIONS:
            raise ValueError(
                f"{label}: cannot contain more than "
                f"{MAX_EXCLUSIONS} exclusions."
            )

        if not all(
            isinstance(value, str) and value.strip()
            for value in excludes
        ):
            raise ValueError(
                f"{label}: exclusions must be non-empty strings."
            )

        normalized_exclusions = [
            normalize_text(value)
            for value in excludes
        ]

        if len(set(normalized_exclusions)) != len(excludes):
            raise ValueError(
                f"{label}: duplicate exclusion."
            )


# --------------------------------------------------
# STRUCTURED PRACTICE QUESTION VALIDATION
# --------------------------------------------------

def validate_structured_practice_question(
    question,
    question_number
):
    if not isinstance(question, dict):
        raise ValueError(
            f"Question {question_number} must be a dictionary."
        )

    required_fields = {
        "question",
        "expected_answer",
        "essential_concepts",
        "optional_concepts",
        "common_misconceptions"
    }

    if set(question.keys()) != required_fields:
        raise ValueError(
            f"Question {question_number} must contain exactly "
            "the required structured question fields."
        )

    for field in ("question", "expected_answer"):
        if (
            not isinstance(question[field], str)
            or not question[field].strip()
        ):
            raise ValueError(
                f"Question {question_number}: "
                f"{field} must be non-empty text."
            )

    essential = question["essential_concepts"]
    optional = question["optional_concepts"]
    misconceptions = question["common_misconceptions"]

    if not isinstance(essential, list) or not essential:
        raise ValueError(
            f"Question {question_number} needs essential criteria."
        )

    if not isinstance(optional, list):
        raise ValueError(
            f"Question {question_number}: "
            "optional_concepts must be a list."
        )

    # Shared sets are important:
    # duplicates across essential and optional criteria
    # must also be detected.
    seen_concepts = set()
    seen_evidence = set()

    validate_rubric_concepts(
        essential,
        question_number,
        "essential_concepts",
        seen_concepts=seen_concepts,
        seen_evidence=seen_evidence
    )

    validate_rubric_concepts(
        optional,
        question_number,
        "optional_concepts",
        seen_concepts=seen_concepts,
        seen_evidence=seen_evidence
    )

    if not isinstance(misconceptions, list):
        raise ValueError(
            f"Question {question_number}: "
            "common_misconceptions must be a list."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in misconceptions
    ):
        raise ValueError(
            f"Question {question_number}: "
            "misconceptions must contain non-empty strings."
        )

    total_marks = sum(
        item["marks"]
        for item in essential + optional
    )

    if total_marks != EXPECTED_RUBRIC_TOTAL:
        raise ValueError(
            f"Question {question_number}: rubric totals "
            f"{total_marks}, but must total "
            f"{EXPECTED_RUBRIC_TOTAL}."
        )


# --------------------------------------------------
# COMPLETE ACTIVITY VALIDATION
# --------------------------------------------------

def validate_activity(activity):
    """
    Validate both legacy and structured learning activities.
    """

    if not isinstance(activity, dict):
        raise ValueError(
            "Activity must be provided as a dictionary."
        )

    required_fields = {
        "title",
        "lesson",
        "key_concepts",
        "worked_examples",
        "practice_questions",
        "recap"
    }

    if set(activity.keys()) != required_fields:
        raise ValueError(
            "Activity must contain exactly the required fields."
        )

    for field in ("title", "lesson"):
        if (
            not isinstance(activity[field], str)
            or not activity[field].strip()
        ):
            raise ValueError(
                f"Activity {field} must not be empty."
            )

    validate_string_list(
        activity, "key_concepts", minimum=1
    )

    validate_string_list(
        activity, "worked_examples", minimum=2
    )

    validate_string_list(
        activity, "recap", minimum=1
    )

    questions = activity["practice_questions"]

    if not isinstance(questions, list):
        raise ValueError(
            "practice_questions must be a list."
        )

    if len(questions) != EXPECTED_PRACTICE_QUESTION_COUNT:
        raise ValueError(
            "Activity must contain exactly 3 practice questions."
        )

    for index, question in enumerate(questions, start=1):

        if isinstance(question, str):
            if not question.strip():
                raise ValueError(
                    f"Question {index} cannot be empty."
                )

        elif isinstance(question, dict):
            validate_structured_practice_question(
                question,
                question_number=index
            )

        else:
            raise ValueError(
                f"Question {index} must be a string "
                "or structured question dictionary."
            )


# --------------------------------------------------
# SAVE LEARNING ACTIVITY
# --------------------------------------------------

def save_learning_activity(
    employee_id,
    skill_id,
    objective_id,
    action_code,
    activity
):
    """
    Save a new learning activity.

    Each call creates a new record. Existing activities
    and practice attempts are never overwritten.
    """

    validate_positive_integer(employee_id, "Employee ID")
    validate_positive_integer(skill_id, "Skill ID")
    validate_positive_integer(objective_id, "Objective ID")

    if not isinstance(action_code, str) or not action_code.strip():
        raise ValueError("Action code must not be empty.")

    validate_activity(activity)

    activity_json = json.dumps(
        activity,
        ensure_ascii=False
    )

    connection = get_connection()

    try:
        objective = connection.execute(
            """
            SELECT objective_id
            FROM learning_objectives
            WHERE objective_id = ?
            AND skill_id = ?
            """,
            (objective_id, skill_id)
        ).fetchone()

        if objective is None:
            raise ValueError(
                "The selected objective does not belong "
                "to the selected skill."
            )

        employee = connection.execute(
            """
            SELECT employee_id
            FROM employees
            WHERE employee_id = ?
            """,
            (employee_id,)
        ).fetchone()

        if employee is None:
            raise ValueError(
                f"Employee with ID {employee_id} does not exist."
            )

        cursor = connection.execute(
            """
            INSERT INTO learning_activities (
                employee_id,
                skill_id,
                objective_id,
                action_code,
                title,
                activity_content
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                employee_id,
                skill_id,
                objective_id,
                action_code,
                activity["title"],
                activity_json
            )
        )

        activity_id = cursor.lastrowid
        connection.commit()

        return get_learning_activity(
            activity_id=activity_id,
            employee_id=employee_id
        )

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# --------------------------------------------------
# RETRIEVE ONE LEARNING ACTIVITY
# --------------------------------------------------

def get_learning_activity(activity_id, employee_id):
    validate_positive_integer(activity_id, "Activity ID")
    validate_positive_integer(employee_id, "Employee ID")

    connection = get_connection()

    try:
        row = connection.execute(
            """
            SELECT
                activity_id,
                employee_id,
                skill_id,
                objective_id,
                action_code,
                title,
                activity_content,
                activity_status,
                created_at,
                updated_at
            FROM learning_activities
            WHERE activity_id = ?
            AND employee_id = ?
            """,
            (activity_id, employee_id)
        ).fetchone()

        if row is None:
            return None

        result = dict(row)

        try:
            result["activity"] = json.loads(
                result.pop("activity_content")
            )
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Stored activity JSON is invalid: {error}"
            ) from error

        return result

    finally:
        connection.close()


# --------------------------------------------------
# RETRIEVE LATEST ACTIVE ACTIVITY
# --------------------------------------------------

def get_latest_learning_activity(employee_id, objective_id):
    validate_positive_integer(employee_id, "Employee ID")
    validate_positive_integer(objective_id, "Objective ID")

    connection = get_connection()

    try:
        row = connection.execute(
            """
            SELECT activity_id
            FROM learning_activities
            WHERE employee_id = ?
            AND objective_id = ?
            AND activity_status = 'Active'
            ORDER BY activity_id DESC
            LIMIT 1
            """
        , (employee_id, objective_id)).fetchone()

        if row is None:
            return None

        activity_id = row["activity_id"]

    finally:
        connection.close()

    return get_learning_activity(
        activity_id=activity_id,
        employee_id=employee_id
    )


# --------------------------------------------------
# RETRIEVE EMPLOYEE ACTIVITY HISTORY
# --------------------------------------------------

def get_employee_learning_activities(employee_id):
    validate_positive_integer(employee_id, "Employee ID")

    connection = get_connection()

    try:
        rows = connection.execute(
            """
            SELECT
                activity_id,
                employee_id,
                skill_id,
                objective_id,
                action_code,
                title,
                activity_status,
                created_at,
                updated_at
            FROM learning_activities
            WHERE employee_id = ?
            ORDER BY activity_id DESC
            """,
            (employee_id,)
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()


# --------------------------------------------------
# UPDATE ACTIVITY STATUS
# --------------------------------------------------

def update_learning_activity_status(
    activity_id,
    employee_id,
    new_status
):
    validate_positive_integer(activity_id, "Activity ID")
    validate_positive_integer(employee_id, "Employee ID")

    valid_statuses = {
        "Active",
        "Completed",
        "Archived"
    }

    if new_status not in valid_statuses:
        raise ValueError(
            f"Status must be one of: {sorted(valid_statuses)}"
        )

    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            UPDATE learning_activities
            SET
                activity_status = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE activity_id = ?
            AND employee_id = ?
            """,
            (new_status, activity_id, employee_id)
        )

        if cursor.rowcount == 0:
            connection.rollback()
            return False

        connection.commit()
        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# --------------------------------------------------
# DATABASE SUMMARY
# --------------------------------------------------

def get_learning_activity_database_summary():
    connection = get_connection()

    try:
        activity_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM learning_activities
            """
        ).fetchone()[0]

        practice_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM practice_attempts
            """
        ).fetchone()[0]

        return {
            "learning_activities": activity_count,
            "practice_attempts": practice_count
        }

    finally:
        connection.close()


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    print("Learning activity repository loaded successfully.")
    print(get_learning_activity_database_summary())
