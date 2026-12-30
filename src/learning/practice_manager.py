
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

from learning.learning_activity_repository import (
    initialize_learning_activity_tables
)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate_positive_integer(value, field_name):
    """Validate a positive integer."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(
            f"{field_name} must be a positive integer."
        )


def validate_answer(employee_answer):
    """Validate the employee's submitted answer."""

    if not isinstance(employee_answer, str):
        raise ValueError(
            "Employee answer must be text."
        )

    if not employee_answer.strip():
        raise ValueError(
            "Employee answer cannot be empty."
        )

    return employee_answer.strip()


# --------------------------------------------------
# LOAD AND VALIDATE ACTIVITY CONTENT
# --------------------------------------------------

def load_activity_content(activity_content):
    """Parse saved activity JSON and validate its structure."""

    try:
        activity = json.loads(activity_content)

    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError(
            f"Stored activity content is invalid: {error}"
        ) from error

    if not isinstance(activity, dict):
        raise ValueError(
            "Stored activity content must be a JSON object."
        )

    questions = activity.get("practice_questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "The saved activity has no valid practice questions."
        )

    return activity


# --------------------------------------------------
# EXTRACT QUESTION TEXT
# --------------------------------------------------

def extract_question_text(question, question_number):
    """
    Support both legacy string questions and structured questions.

    Legacy:
        "What is a variable?"

    Structured:
        {
            "question": "What is a variable?",
            "expected_answer": "...",
            "essential_concepts": [...]
        }

    The rubric remains in activity_content.
    """

    if isinstance(question, str):

        question_text = question

    elif isinstance(question, dict):

        question_text = question.get("question")

    else:

        raise ValueError(
            f"Practice question {question_number} "
            "must be a string or structured object."
        )

    if (
        not isinstance(question_text, str)
        or not question_text.strip()
    ):
        raise ValueError(
            f"Practice question {question_number} "
            "does not contain valid question text."
        )

    return question_text.strip()


# --------------------------------------------------
# GET ACTIVITY QUESTION
# --------------------------------------------------

def get_activity_question(
    connection,
    activity_id,
    employee_id,
    question_index
):
    """
    Retrieve a question from a saved activity.

    Supports both legacy and structured question formats.

    The activity must belong to the employee.
    """

    row = connection.execute(
        """
        SELECT
            activity_id,
            employee_id,
            activity_content,
            activity_status
        FROM learning_activities
        WHERE activity_id = ?
        AND employee_id = ?
        """,
        (activity_id, employee_id)
    ).fetchone()

    if row is None:
        raise ValueError(
            "Learning activity was not found for this employee."
        )

    if row["activity_status"] == "Archived":
        raise ValueError(
            "Practice cannot be submitted for an archived activity."
        )

    activity = load_activity_content(
        row["activity_content"]
    )

    questions = activity["practice_questions"]

    if question_index > len(questions):
        raise ValueError(
            "Question number does not exist in this activity."
        )

    question = questions[question_index - 1]

    return extract_question_text(
        question=question,
        question_number=question_index
    )


# --------------------------------------------------
# SUBMIT PRACTICE ANSWER
# --------------------------------------------------

def submit_practice_answer(
    employee_id,
    activity_id,
    question_index,
    employee_answer
):
    """
    Save an employee's answer to a practice question.

    Answers are initially saved with Pending evaluation status.

    Multiple attempts are allowed and retained in history.

    The structured rubric remains in the saved activity JSON.
    """

    validate_positive_integer(employee_id, "Employee ID")
    validate_positive_integer(activity_id, "Activity ID")
    validate_positive_integer(question_index, "Question number")

    employee_answer = validate_answer(employee_answer)

    initialize_learning_activity_tables()

    connection = get_connection()

    try:

        connection.execute("BEGIN IMMEDIATE")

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

        question_text = get_activity_question(
            connection=connection,
            activity_id=activity_id,
            employee_id=employee_id,
            question_index=question_index
        )

        cursor = connection.execute(
            """
            INSERT INTO practice_attempts (
                activity_id,
                employee_id,
                question_index,
                question_text,
                employee_answer,
                evaluation_status
            )
            VALUES (?, ?, ?, ?, ?, 'Pending')
            """,
            (
                activity_id,
                employee_id,
                question_index,
                question_text,
                employee_answer
            )
        )

        attempt_id = cursor.lastrowid

        connection.commit()

        return get_practice_attempt(
            attempt_id=attempt_id,
            employee_id=employee_id
        )

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


# --------------------------------------------------
# RETRIEVE ONE PRACTICE ATTEMPT
# --------------------------------------------------

def get_practice_attempt(
    attempt_id,
    employee_id
):
    """Retrieve one practice attempt belonging to an employee."""

    validate_positive_integer(attempt_id, "Attempt ID")
    validate_positive_integer(employee_id, "Employee ID")

    connection = get_connection()

    try:

        row = connection.execute(
            """
            SELECT
                attempt_id,
                activity_id,
                employee_id,
                question_index,
                question_text,
                employee_answer,
                evaluation_status,
                score,
                feedback,
                attempted_at,
                evaluated_at
            FROM practice_attempts
            WHERE attempt_id = ?
            AND employee_id = ?
            """,
            (attempt_id, employee_id)
        ).fetchone()

        if row is None:
            return None

        return dict(row)

    finally:

        connection.close()


# --------------------------------------------------
# GET ATTEMPTS FOR ONE ACTIVITY
# --------------------------------------------------

def get_activity_practice_attempts(
    activity_id,
    employee_id
):
    """Retrieve all attempts for one employee and activity."""

    validate_positive_integer(activity_id, "Activity ID")
    validate_positive_integer(employee_id, "Employee ID")

    connection = get_connection()

    try:

        activity = connection.execute(
            """
            SELECT activity_id
            FROM learning_activities
            WHERE activity_id = ?
            AND employee_id = ?
            """,
            (activity_id, employee_id)
        ).fetchone()

        if activity is None:
            raise ValueError(
                "Learning activity was not found for this employee."
            )

        rows = connection.execute(
            """
            SELECT
                attempt_id,
                activity_id,
                employee_id,
                question_index,
                question_text,
                employee_answer,
                evaluation_status,
                score,
                feedback,
                attempted_at,
                evaluated_at
            FROM practice_attempts
            WHERE activity_id = ?
            AND employee_id = ?
            ORDER BY attempt_id ASC
            """,
            (activity_id, employee_id)
        ).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    finally:

        connection.close()


# --------------------------------------------------
# GET EMPLOYEE PRACTICE HISTORY
# --------------------------------------------------

def get_employee_practice_history(employee_id):
    """Retrieve all practice attempts made by an employee."""

    validate_positive_integer(employee_id, "Employee ID")

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT
                p.attempt_id,
                p.activity_id,
                p.employee_id,
                p.question_index,
                p.question_text,
                p.employee_answer,
                p.evaluation_status,
                p.score,
                p.feedback,
                p.attempted_at,
                p.evaluated_at,
                l.title AS activity_title,
                l.objective_id
            FROM practice_attempts p

            JOIN learning_activities l
                ON p.activity_id = l.activity_id

            WHERE p.employee_id = ?

            ORDER BY p.attempt_id DESC
            """,
            (employee_id,)
        ).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    finally:

        connection.close()


# --------------------------------------------------
# PRACTICE SUMMARY
# --------------------------------------------------

def get_practice_summary(employee_id):
    """Return basic practice activity statistics."""

    validate_positive_integer(employee_id, "Employee ID")

    connection = get_connection()

    try:

        row = connection.execute(
            """
            SELECT
                COUNT(*) AS total_attempts,

                COUNT(
                    CASE
                        WHEN evaluation_status = 'Pending'
                        THEN 1
                    END
                ) AS pending_attempts,

                COUNT(
                    CASE
                        WHEN evaluation_status = 'Evaluated'
                        THEN 1
                    END
                ) AS evaluated_attempts,

                COUNT(
                    DISTINCT activity_id
                ) AS activities_practiced

            FROM practice_attempts

            WHERE employee_id = ?
            """,
            (employee_id,)
        ).fetchone()

        return dict(row)

    finally:

        connection.close()


# --------------------------------------------------
# NORMALIZE STORED FEEDBACK FOR DISPLAY
# --------------------------------------------------

def normalize_feedback_for_display(feedback):
    """
    Support both legacy plain-text feedback and newer JSON feedback.

    This function only prepares feedback for display.
    It does not modify the database value.
    """

    if feedback is None:
        return None

    if not isinstance(feedback, str):
        return feedback

    feedback = feedback.strip()

    if not feedback:
        return None

    try:
        parsed_feedback = json.loads(feedback)

    except (json.JSONDecodeError, TypeError):
        # Older evaluations stored feedback as plain text.
        return feedback

    if not isinstance(parsed_feedback, dict):
        return feedback

    return parsed_feedback


# --------------------------------------------------
# DISPLAY ONE ATTEMPT'S FEEDBACK
# --------------------------------------------------

def display_attempt_feedback(feedback):
    """Display legacy or structured evaluation feedback clearly."""

    normalized = normalize_feedback_for_display(feedback)

    if normalized is None:
        print("Feedback: Not available.")
        return

    # Legacy plain-text feedback.
    if isinstance(normalized, str):
        print("Feedback:", normalized)
        return

    if not isinstance(normalized, dict):
        print("Feedback:", normalized)
        return

    print(
        "Evaluation Type:",
        normalized.get("evaluation_type", "General")
    )

    print("\nFeedback:")
    print(
        normalized.get(
            "feedback",
            "No feedback text available."
        )
    )

    strengths = normalized.get("strengths", [])

    if isinstance(strengths, list) and strengths:
        print("\nStrengths:")

        for item in strengths:
            print(f"  - {item}")

    areas_to_improve = normalized.get(
        "areas_to_improve",
        []
    )

    if (
        isinstance(areas_to_improve, list)
        and areas_to_improve
    ):
        print("\nAreas to Improve:")

        for item in areas_to_improve:
            print(f"  - {item}")

    criterion_scores = normalized.get(
        "criterion_scores",
        []
    )

    if isinstance(criterion_scores, list) and criterion_scores:
        print("\nCriterion-Level Results:")

        for criterion in criterion_scores:

            if not isinstance(criterion, dict):
                continue

            criterion_id = criterion.get(
                "criterion_id",
                "Unknown"
            )

            concept = criterion.get(
                "concept",
                "Unnamed criterion"
            )

            awarded = criterion.get(
                "awarded_marks",
                0
            )

            maximum = criterion.get(
                "maximum_marks",
                0
            )

            print(f"\n  {criterion_id}: {concept}")
            print(f"  Marks: {awarded}/{maximum}")

            reason = criterion.get("reason")

            if reason:
                print(f"  Reason: {reason}")


# --------------------------------------------------
# DISPLAY PRACTICE HISTORY
# --------------------------------------------------

def display_practice_history(employee_id):

    history = get_employee_practice_history(
        employee_id
    )

    summary = get_practice_summary(
        employee_id
    )

    print("\n" + "=" * 70)
    print("WORKMATE AI - EMPLOYEE PRACTICE HISTORY")
    print("=" * 70)

    print(f"\nEmployee ID: {employee_id}")

    print("\nPRACTICE SUMMARY")
    print("-" * 70)

    print(
        "Total Attempts:",
        summary["total_attempts"]
    )

    print(
        "Pending Evaluation:",
        summary["pending_attempts"]
    )

    print(
        "Evaluated Attempts:",
        summary["evaluated_attempts"]
    )

    print(
        "Activities Practiced:",
        summary["activities_practiced"]
    )

    print("\nATTEMPT HISTORY")
    print("-" * 70)

    if not history:
        print("No practice attempts found.")

    for attempt in history:

        print(f"\nAttempt ID: {attempt['attempt_id']}")

        print(f"Activity: {attempt['activity_title']}")

        print(f"Question Number: {attempt['question_index']}")

        print(f"Question: {attempt['question_text']}")

        print(f"Employee Answer: {attempt['employee_answer']}")

        print(
            "Evaluation Status:",
            attempt["evaluation_status"]
        )

        print("Score:", attempt["score"])

        print("\nEVALUATION FEEDBACK")
        print("-" * 70)

        display_attempt_feedback(
            attempt["feedback"]
        )

        print("\nAttempted At:", attempt["attempted_at"])

        print("Evaluated At:", attempt["evaluated_at"])

    print("\n" + "=" * 70)


# --------------------------------------------------
# MAIN TEST
# --------------------------------------------------

if __name__ == "__main__":

    try:

        display_practice_history(
            employee_id=1
        )

    except Exception as error:

        print("\nPractice manager failed:")
        print(error)
