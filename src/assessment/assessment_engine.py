
"""
WorkMate AI - Initial Skill Assessment Engine

Responsibilities:
    1. Add centrally maintained assessment questions.
    2. Retrieve questions by skill.
    3. Evaluate employee answers.
    4. Store assessment results.
    5. Retrieve employee assessment history.

Database:
    data/workmate.db
"""

import json
import sqlite3
import sys

from pathlib import Path


# --------------------------------------------------
# PROJECT PATHS AND IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from database.database import get_connection


# --------------------------------------------------
# VALIDATION SETTINGS
# --------------------------------------------------

VALID_DIFFICULTY_LEVELS = [
    "Beginner",
    "Intermediate",
    "Advanced"
]


# --------------------------------------------------
# FORMAT ASSESSMENT RECORD
# --------------------------------------------------

def format_assessment(row):
    """
    Converts an assessment database row into a dictionary.

    Options are stored as JSON text in SQLite.
    """

    if row is None:
        return None

    assessment = dict(row)

    assessment["options"] = json.loads(
        assessment["options"]
    )

    return assessment


# --------------------------------------------------
# 1. ADD ASSESSMENT QUESTION
# --------------------------------------------------

def add_assessment(
    skill_id,
    question,
    options,
    correct_answer,
    difficulty_level,
    explanation=None
):
    """
    Adds a centrally maintained MCQ to the assessment bank.

    Example:
        add_assessment(
            skill_id=1,
            question="Which keyword defines a function?",
            options=["function", "def", "fun", "define"],
            correct_answer="def",
            difficulty_level="Beginner",
            explanation="Python uses def to define functions."
        )
    """

    if not isinstance(skill_id, int) or isinstance(skill_id, bool) or skill_id <= 0:
        raise ValueError("Skill ID must be a positive integer.")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(options, list) or len(options) < 2:
        raise ValueError("At least two answer options are required.")

    for option in options:

        if not isinstance(option, str) or not option.strip():
            raise ValueError("Every option must be a non-empty string.")

    cleaned_options = [
        option.strip() for option in options
    ]

    if len(cleaned_options) != len(set(cleaned_options)):
        raise ValueError("Duplicate answer options are not allowed.")

    if (
        not isinstance(correct_answer, str)
        or not correct_answer.strip()
    ):
        raise ValueError("Correct answer cannot be empty.")

    correct_answer = correct_answer.strip()

    if correct_answer not in cleaned_options:
        raise ValueError(
            "Correct answer must match one of the provided options."
        )

    if difficulty_level not in VALID_DIFFICULTY_LEVELS:
        raise ValueError(
            "Difficulty must be Beginner, Intermediate, or Advanced."
        )

    if explanation is not None and not isinstance(explanation, str):
        raise ValueError("Explanation must be a string.")

    if explanation is not None:
        explanation = explanation.strip() or None

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # Verify that the skill exists.

        cursor.execute(
            """
            SELECT skill_id
            FROM skills
            WHERE skill_id = ?
            """,
            (skill_id,)
        )

        if cursor.fetchone() is None:
            raise ValueError("The specified skill does not exist.")

        cursor.execute(
            """
            INSERT INTO assessments (
                skill_id,
                question,
                options,
                correct_answer,
                explanation,
                difficulty_level
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                skill_id,
                question.strip(),
                json.dumps(cleaned_options),
                correct_answer,
                explanation,
                difficulty_level
            )
        )

        assessment_id = cursor.lastrowid

        connection.commit()

        return get_assessment_by_id(assessment_id)

    except sqlite3.IntegrityError as error:

        connection.rollback()

        raise ValueError(
            f"Could not add assessment: {error}"
        ) from error

    finally:

        connection.close()


# --------------------------------------------------
# 2. GET ASSESSMENT BY ID
# --------------------------------------------------

def get_assessment_by_id(assessment_id):
    """
    Retrieves one assessment question.

    Internal function: includes the correct answer.
    Do not expose this complete result directly to employees.
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM assessments
            WHERE assessment_id = ?
            """,
            (assessment_id,)
        )

        row = cursor.fetchone()

        return format_assessment(row)

    finally:

        connection.close()


# --------------------------------------------------
# 3. GET QUESTIONS BY SKILL
# --------------------------------------------------

def get_assessments_by_skill(skill_id, difficulty_level=None):
    """
    Retrieves assessment questions for a particular skill.

    By default, all difficulty levels are returned.

    Correct answers and explanations are deliberately excluded
    from the employee-facing question data.
    """

    if not isinstance(skill_id, int) or isinstance(skill_id, bool) or skill_id <= 0:
        raise ValueError("Skill ID must be a positive integer.")

    if (
        difficulty_level is not None
        and difficulty_level not in VALID_DIFFICULTY_LEVELS
    ):
        raise ValueError("Invalid difficulty level.")

    connection = get_connection()

    try:

        cursor = connection.cursor()

        if difficulty_level is None:

            cursor.execute(
                """
                SELECT
                    assessment_id,
                    skill_id,
                    question,
                    options,
                    difficulty_level

                FROM assessments

                WHERE skill_id = ?

                ORDER BY assessment_id
                """,
                (skill_id,)
            )

        else:

            cursor.execute(
                """
                SELECT
                    assessment_id,
                    skill_id,
                    question,
                    options,
                    difficulty_level

                FROM assessments

                WHERE skill_id = ?
                AND difficulty_level = ?

                ORDER BY assessment_id
                """,
                (skill_id, difficulty_level)
            )

        rows = cursor.fetchall()

        assessments = []

        for row in rows:

            assessment = dict(row)

            assessment["options"] = json.loads(
                assessment["options"]
            )

            assessments.append(assessment)

        return assessments

    finally:

        connection.close()


# --------------------------------------------------
# 4. SUBMIT AND EVALUATE ANSWER
# --------------------------------------------------

def submit_answer(
    employee_id,
    assessment_id,
    employee_answer
):
    """
    Evaluates an employee's answer and stores the result.

    Scoring:
        Correct answer   = 100
        Incorrect answer = 0

    Returns feedback after evaluation.
    """

    if not isinstance(employee_id, int) or isinstance(employee_id, bool) or employee_id <= 0:
        raise ValueError("Employee ID must be a positive integer.")

    if not isinstance(assessment_id, int) or isinstance(assessment_id, bool) or assessment_id <= 0:
        raise ValueError("Assessment ID must be a positive integer.")

    if not isinstance(employee_answer, str) or not employee_answer.strip():
        raise ValueError("Employee answer cannot be empty.")

    employee_answer = employee_answer.strip()

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # ------------------------------------------
        # VERIFY EMPLOYEE
        # ------------------------------------------

        cursor.execute(
            """
            SELECT employee_id
            FROM employees
            WHERE employee_id = ?
            """,
            (employee_id,)
        )

        if cursor.fetchone() is None:
            raise ValueError("Employee does not exist.")

        # ------------------------------------------
        # RETRIEVE CORRECT ANSWER
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                correct_answer,
                explanation

            FROM assessments

            WHERE assessment_id = ?
            """,
            (assessment_id,)
        )

        assessment = cursor.fetchone()

        if assessment is None:
            raise ValueError("Assessment question does not exist.")

        correct_answer = assessment["correct_answer"]

        explanation = assessment["explanation"]

        # ------------------------------------------
        # EVALUATE ANSWER
        # ------------------------------------------

        is_correct = (
            employee_answer.casefold()
            == correct_answer.casefold()
        )

        score = 100.0 if is_correct else 0.0

        # ------------------------------------------
        # SAVE RESULT
        # ------------------------------------------

        cursor.execute(
            """
            INSERT INTO assessment_results (
                employee_id,
                assessment_id,
                employee_answer,
                is_correct,
                score
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                employee_id,
                assessment_id,
                employee_answer,
                int(is_correct),
                score
            )
        )

        result_id = cursor.lastrowid

        connection.commit()

        return {
            "result_id": result_id,
            "employee_id": employee_id,
            "assessment_id": assessment_id,
            "employee_answer": employee_answer,
            "is_correct": is_correct,
            "score": score,
            "correct_answer": correct_answer,
            "explanation": explanation
        }

    except sqlite3.Error:

        connection.rollback()

        raise

    finally:

        connection.close()


# --------------------------------------------------
# 5. GET EMPLOYEE ASSESSMENT RESULTS
# --------------------------------------------------

def get_employee_assessment_results(employee_id):
    """
    Retrieves all assessment attempts made by an employee.
    """

    if not isinstance(employee_id, int) or isinstance(employee_id, bool) or employee_id <= 0:
        raise ValueError("Employee ID must be a positive integer.")

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                assessment_results.result_id,
                assessment_results.employee_id,
                assessment_results.assessment_id,
                assessments.question,
                assessments.difficulty_level,
                assessment_results.employee_answer,
                assessment_results.is_correct,
                assessment_results.score,
                assessment_results.attempted_at

            FROM assessment_results

            JOIN assessments
                ON assessment_results.assessment_id =
                   assessments.assessment_id

            WHERE assessment_results.employee_id = ?

            ORDER BY assessment_results.result_id
            """,
            (employee_id,)
        )

        rows = cursor.fetchall()

        return [
            dict(row)
            for row in rows
        ]

    finally:

        connection.close()


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\nWorkMate AI - Initial Skill Assessment Engine")

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            "SELECT COUNT(*) AS total FROM assessments"
        )

        assessment_count = cursor.fetchone()["total"]

        cursor.execute(
            "SELECT COUNT(*) AS total FROM assessment_results"
        )

        result_count = cursor.fetchone()["total"]

        print("\nDatabase connection successful.")

        print(f"Assessment questions: {assessment_count}")

        print(f"Stored assessment results: {result_count}")

        print("\nAvailable operations:")
        print("1. Add assessment questions")
        print("2. Retrieve questions by skill")
        print("3. Submit employee answers")
        print("4. View employee assessment history")

    finally:

        connection.close()
