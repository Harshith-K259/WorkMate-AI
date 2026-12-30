
"""
WorkMate AI - Assessment Session Manager

Responsibilities:
    1. Generate and persist adaptive assessment sessions.
    2. Store the questions assigned to each session.
    3. Retrieve and resume active sessions.
    4. Submit and evaluate answers transactionally.
    5. Prevent duplicate submissions.
    6. Calculate session scores.
    7. Reveal correct answers only after submission.

Database:
    data/workmate.db

Important:
    This module does not modify the ChromaDB knowledge base.
    Existing assessment history is preserved.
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

from assessment.adaptive_assessment import (
    generate_adaptive_assessment
)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate_positive_integer(value, field_name):

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise ValueError(
            f"{field_name} must be a positive integer."
        )


def validate_employee(employee_id):

    validate_positive_integer(
        employee_id,
        "Employee ID"
    )


def validate_session_id(session_id):

    validate_positive_integer(
        session_id,
        "Session ID"
    )


# --------------------------------------------------
# DATABASE ROW FORMATTING
# --------------------------------------------------

def format_session(row):

    if row is None:
        return None

    return dict(row)


def format_session_question(row):

    if row is None:
        return None

    question = dict(row)

    question["options"] = json.loads(
        question["options"]
    )

    return question


# --------------------------------------------------
# 1. START ASSESSMENT SESSION
# --------------------------------------------------

def start_assessment_session(
    employee_id,
    skill_id,
    question_limit=3
):
    """
    Generates an adaptive assessment and stores it
    as a persistent assessment session.

    The selected questions are stored in their
    assigned order.

    Returns:
        Session details and safe employee-facing questions.
    """

    validate_employee(employee_id)

    validate_positive_integer(
        skill_id,
        "Skill ID"
    )

    validate_positive_integer(
        question_limit,
        "Question limit"
    )

    # ----------------------------------------------
    # GENERATE ADAPTIVE QUESTIONS
    # ----------------------------------------------

    adaptive_result = generate_adaptive_assessment(
        employee_id=employee_id,
        skill_id=skill_id,
        question_limit=question_limit
    )

    if not adaptive_result["success"]:

        return {
            "success": False,
            "status": adaptive_result["status"],
            "message": adaptive_result["message"],
            "session": None,
        }

    questions = adaptive_result["questions"]

    if not questions:
        raise ValueError(
            "Adaptive assessment returned no questions."
        )

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # ------------------------------------------
        # VERIFY EMPLOYEE AND SKILL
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

        cursor.execute(
            """
            SELECT skill_id
            FROM skills
            WHERE skill_id = ?
            """,
            (skill_id,)
        )

        if cursor.fetchone() is None:
            raise ValueError("Skill does not exist.")

        # ------------------------------------------
        # CREATE SESSION
        # ------------------------------------------

        cursor.execute(
            """
            INSERT INTO assessment_sessions (
                employee_id,
                skill_id,
                status,
                target_difficulty,
                total_questions
            )
            VALUES (?, ?, 'In Progress', ?, ?)
            """,
            (
                employee_id,
                skill_id,
                adaptive_result["target_difficulty"],
                len(questions)
            )
        )

        session_id = cursor.lastrowid

        # ------------------------------------------
        # STORE SELECTED QUESTIONS
        # ------------------------------------------

        for question_order, question in enumerate(
            questions,
            start=1
        ):

            cursor.execute(
                """
                INSERT INTO assessment_session_questions (
                    session_id,
                    assessment_id,
                    question_order
                )
                VALUES (?, ?, ?)
                """,
                (
                    session_id,
                    question["assessment_id"],
                    question_order
                )
            )

        connection.commit()

        # ------------------------------------------
        # RETURN SAFE SESSION DETAILS
        # ------------------------------------------

        session = get_assessment_session(
            session_id=session_id,
            employee_id=employee_id
        )

        return {
            "success": True,
            "status": "Created",
            "message": (
                "Assessment session created successfully."
            ),
            "session": session,
        }

    except (sqlite3.Error, ValueError):

        connection.rollback()

        raise

    finally:

        connection.close()


# --------------------------------------------------
# 2. GET ASSESSMENT SESSION
# --------------------------------------------------

def get_assessment_session(
    session_id,
    employee_id
):
    """
    Retrieves a session belonging to an employee.

    Pending questions:
        Correct answers and explanations are excluded.

    Submitted questions:
        Feedback is available because the employee
        has already submitted an answer.
    """

    validate_session_id(session_id)

    validate_employee(employee_id)

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # ------------------------------------------
        # RETRIEVE SESSION
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                s.session_id,
                s.employee_id,
                s.skill_id,
                sk.skill_name,
                s.status,
                s.target_difficulty,
                s.total_questions,
                s.correct_count,
                s.total_score,
                s.started_at,
                s.completed_at

            FROM assessment_sessions s

            JOIN skills sk
                ON s.skill_id = sk.skill_id

            WHERE s.session_id = ?
            AND s.employee_id = ?
            """,
            (
                session_id,
                employee_id
            )
        )

        session_row = cursor.fetchone()

        if session_row is None:

            raise ValueError(
                "Assessment session does not exist "
                "or does not belong to this employee."
            )

        session = format_session(session_row)

        # ------------------------------------------
        # RETRIEVE SESSION QUESTIONS
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                sq.session_question_id,
                sq.session_id,
                sq.assessment_id,
                sq.question_order,
                sq.employee_answer,
                sq.is_correct,
                sq.score,
                sq.result_id,
                sq.submitted_at,

                a.question,
                a.options,
                a.difficulty_level

            FROM assessment_session_questions sq

            JOIN assessments a
                ON sq.assessment_id = a.assessment_id

            WHERE sq.session_id = ?

            ORDER BY sq.question_order
            """,
            (session_id,)
        )

        question_rows = cursor.fetchall()

        questions = []

        for row in question_rows:

            question = format_session_question(row)

            question["submitted"] = (
                question["result_id"] is not None
            )

            # --------------------------------------
            # REVEAL FEEDBACK ONLY AFTER SUBMISSION
            # --------------------------------------

            if question["submitted"]:

                cursor.execute(
                    """
                    SELECT
                        correct_answer,
                        explanation

                    FROM assessments

                    WHERE assessment_id = ?
                    """,
                    (question["assessment_id"],)
                )

                feedback = cursor.fetchone()

                question["correct_answer"] = (
                    feedback["correct_answer"]
                )

                question["explanation"] = (
                    feedback["explanation"]
                )

            questions.append(question)

        session["questions"] = questions

        session["submitted_questions"] = sum(
            1
            for question in questions
            if question["submitted"]
        )

        session["remaining_questions"] = (
            session["total_questions"]
            - session["submitted_questions"]
        )

        return session

    finally:

        connection.close()


# --------------------------------------------------
# 3. GET EMPLOYEE ACTIVE SESSIONS
# --------------------------------------------------

def get_active_assessment_sessions(employee_id):
    """
    Retrieves all active assessment sessions belonging
    to an employee.

    Useful for displaying assessments that can be resumed.
    """

    validate_employee(employee_id)

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                s.session_id,
                s.employee_id,
                s.skill_id,
                sk.skill_name,
                s.status,
                s.target_difficulty,
                s.total_questions,
                s.correct_count,
                s.total_score,
                s.started_at

            FROM assessment_sessions s

            JOIN skills sk
                ON s.skill_id = sk.skill_id

            WHERE s.employee_id = ?
            AND s.status = 'In Progress'

            ORDER BY s.session_id DESC
            """,
            (employee_id,)
        )

        return [
            dict(row)
            for row in cursor.fetchall()
        ]

    finally:

        connection.close()


# --------------------------------------------------
# 4. SUBMIT ANSWER TO SESSION
# --------------------------------------------------

def submit_session_answer(
    employee_id,
    session_id,
    assessment_id,
    employee_answer
):
    """
    Submits one answer within an active session.

    Important:
        Answer insertion, session-question update,
        score calculation and session completion
        happen inside one SQLite transaction.

    Duplicate submissions are rejected.

    Correct answers and explanations are returned
    only after successful submission.
    """

    validate_employee(employee_id)

    validate_session_id(session_id)

    validate_positive_integer(
        assessment_id,
        "Assessment ID"
    )

    if (
        not isinstance(employee_answer, str)
        or not employee_answer.strip()
    ):
        raise ValueError(
            "Employee answer cannot be empty."
        )

    employee_answer = employee_answer.strip()

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # ------------------------------------------
        # START WRITE TRANSACTION
        # ------------------------------------------

        cursor.execute("BEGIN IMMEDIATE")

        # ------------------------------------------
        # VERIFY SESSION OWNERSHIP AND STATUS
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                session_id,
                employee_id,
                skill_id,
                status,
                total_questions

            FROM assessment_sessions

            WHERE session_id = ?
            AND employee_id = ?
            """,
            (
                session_id,
                employee_id
            )
        )

        session = cursor.fetchone()

        if session is None:

            raise ValueError(
                "Assessment session does not exist "
                "or does not belong to this employee."
            )

        if session["status"] != "In Progress":

            raise ValueError(
                "This assessment session is not active."
            )

        # ------------------------------------------
        # VERIFY QUESTION BELONGS TO SESSION
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                session_question_id,
                result_id

            FROM assessment_session_questions

            WHERE session_id = ?
            AND assessment_id = ?
            """,
            (
                session_id,
                assessment_id
            )
        )

        session_question = cursor.fetchone()

        if session_question is None:

            raise ValueError(
                "This question does not belong "
                "to the specified assessment session."
            )

        # ------------------------------------------
        # PREVENT DUPLICATE SUBMISSION
        # ------------------------------------------

        if session_question["result_id"] is not None:

            raise ValueError(
                "This question has already been submitted."
            )

        # ------------------------------------------
        # RETRIEVE QUESTION AND ANSWER KEY
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                skill_id,
                options,
                correct_answer,
                explanation

            FROM assessments

            WHERE assessment_id = ?
            """,
            (assessment_id,)
        )

        assessment = cursor.fetchone()

        if assessment is None:

            raise ValueError(
                "Assessment question does not exist."
            )

        if assessment["skill_id"] != session["skill_id"]:

            raise ValueError(
                "Question does not belong to the session skill."
            )

        options = json.loads(
            assessment["options"]
        )

        # ------------------------------------------
        # VALIDATE SELECTED OPTION
        # ------------------------------------------

        selected_option = None

        for option in options:

            if option.casefold() == employee_answer.casefold():

                selected_option = option

                break

        if selected_option is None:

            raise ValueError(
                "Submitted answer must match one of "
                "the available answer options."
            )

        # ------------------------------------------
        # EVALUATE ANSWER
        # ------------------------------------------

        correct_answer = assessment["correct_answer"]

        is_correct = (
            selected_option.casefold()
            == correct_answer.casefold()
        )

        score = 100.0 if is_correct else 0.0

        # ------------------------------------------
        # INSERT ASSESSMENT RESULT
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
                selected_option,
                int(is_correct),
                score
            )
        )

        result_id = cursor.lastrowid

        # ------------------------------------------
        # UPDATE SESSION QUESTION
        # ------------------------------------------

        cursor.execute(
            """
            UPDATE assessment_session_questions

            SET
                employee_answer = ?,
                is_correct = ?,
                score = ?,
                result_id = ?,
                submitted_at = CURRENT_TIMESTAMP

            WHERE session_id = ?
            AND assessment_id = ?
            AND result_id IS NULL
            """,
            (
                selected_option,
                int(is_correct),
                score,
                result_id,
                session_id,
                assessment_id
            )
        )

        if cursor.rowcount != 1:

            raise ValueError(
                "Question submission could not be recorded."
            )

        # ------------------------------------------
        # CALCULATE SESSION PROGRESS
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                COUNT(*) AS submitted_count,

                COALESCE(
                    SUM(is_correct),
                    0
                ) AS correct_count,

                COALESCE(
                    AVG(score),
                    0
                ) AS average_score

            FROM assessment_session_questions

            WHERE session_id = ?
            AND result_id IS NOT NULL
            """,
            (session_id,)
        )

        statistics = cursor.fetchone()

        submitted_count = statistics["submitted_count"]

        correct_count = statistics["correct_count"]

        total_score = round(
            float(statistics["average_score"]),
            2
        )

        # ------------------------------------------
        # DETERMINE SESSION STATUS
        # ------------------------------------------

        session_completed = (
            submitted_count == session["total_questions"]
        )

        if session_completed:

            cursor.execute(
                """
                UPDATE assessment_sessions

                SET
                    status = 'Completed',
                    correct_count = ?,
                    total_score = ?,
                    completed_at = CURRENT_TIMESTAMP

                WHERE session_id = ?
                """,
                (
                    correct_count,
                    total_score,
                    session_id
                )
            )

        else:

            cursor.execute(
                """
                UPDATE assessment_sessions

                SET
                    correct_count = ?,
                    total_score = ?

                WHERE session_id = ?
                """,
                (
                    correct_count,
                    total_score,
                    session_id
                )
            )

        # ------------------------------------------
        # COMMIT TRANSACTION
        # ------------------------------------------

        connection.commit()

        # ------------------------------------------
        # RETURN POST-SUBMISSION FEEDBACK
        # ------------------------------------------

        return {

            "success": True,

            "session_id": session_id,

            "assessment_id": assessment_id,

            "result_id": result_id,

            "employee_answer": selected_option,

            "is_correct": is_correct,

            "score": score,

            "correct_answer": correct_answer,

            "explanation": assessment["explanation"],

            "session_status": (
                "Completed"
                if session_completed
                else "In Progress"
            ),

            "submitted_questions": submitted_count,

            "total_questions": session["total_questions"],

            "correct_count": correct_count,

            "total_score": total_score,

            "remaining_questions": (
                session["total_questions"]
                - submitted_count
            ),

        }

    except (sqlite3.Error, ValueError):

        connection.rollback()

        raise

    finally:

        connection.close()


# --------------------------------------------------
# 5. GET SESSION FINAL SUMMARY
# --------------------------------------------------

def get_session_summary(
    session_id,
    employee_id
):
    """
    Retrieves the score summary of an employee's session.

    The summary can also be retrieved after restarting
    the application.
    """

    session = get_assessment_session(
        session_id,
        employee_id
    )

    return {

        "session_id": session["session_id"],

        "employee_id": session["employee_id"],

        "skill_id": session["skill_id"],

        "skill_name": session["skill_name"],

        "status": session["status"],

        "target_difficulty": session["target_difficulty"],

        "total_questions": session["total_questions"],

        "submitted_questions": session["submitted_questions"],

        "remaining_questions": session["remaining_questions"],

        "correct_count": session["correct_count"],

        "total_score": session["total_score"],

        "started_at": session["started_at"],

        "completed_at": session["completed_at"],

    }


# --------------------------------------------------
# 6. ABANDON ASSESSMENT SESSION
# --------------------------------------------------

def abandon_assessment_session(
    session_id,
    employee_id
):
    """
    Marks an active assessment session as Abandoned.

    Existing submitted answers are preserved.
    """

    validate_session_id(session_id)

    validate_employee(employee_id)

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("BEGIN IMMEDIATE")

        cursor.execute(
            """
            UPDATE assessment_sessions

            SET status = 'Abandoned'

            WHERE session_id = ?
            AND employee_id = ?
            AND status = 'In Progress'
            """,
            (
                session_id,
                employee_id
            )
        )

        if cursor.rowcount != 1:

            raise ValueError(
                "Active assessment session was not found."
            )

        connection.commit()

        return {
            "success": True,
            "session_id": session_id,
            "status": "Abandoned",
            "message": (
                "Assessment session abandoned. "
                "Previously submitted answers are preserved."
            )
        }

    except (sqlite3.Error, ValueError):

        connection.rollback()

        raise

    finally:

        connection.close()


# --------------------------------------------------
# 7. DISPLAY SESSION
# --------------------------------------------------

def display_assessment_session(session):

    print("\n" + "=" * 65)
    print("WORKMATE AI - ASSESSMENT SESSION")
    print("=" * 65)

    print("\nSession ID:", session["session_id"])

    print("Employee ID:", session["employee_id"])

    print("Skill:", session["skill_name"])

    print("Status:", session["status"])

    print("Difficulty:", session["target_difficulty"])

    print("Total Questions:", session["total_questions"])

    print("Submitted:", session["submitted_questions"])

    print("Remaining:", session["remaining_questions"])

    print("\n" + "-" * 65)

    for question in session["questions"]:

        print(
            f"\nQuestion {question['question_order']}: "
            f"{question['question']}"
        )

        for index, option in enumerate(
            question["options"],
            start=1
        ):

            print(f"  {index}. {option}")

        if question["submitted"]:

            print("\nYour Answer:", question["employee_answer"])

            print(
                "Correct:",
                "Yes" if question["is_correct"] else "No"
            )

            print(
                "Correct Answer:",
                question["correct_answer"]
            )

            print(
                "Explanation:",
                question["explanation"]
            )

        else:

            print("\nStatus: Not Submitted")

    print("\n" + "=" * 65)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\nWorkMate AI - Assessment Session Manager")

    print("\nAvailable operations:")

    print("1. start_assessment_session()")

    print("2. get_assessment_session()")

    print("3. get_active_assessment_sessions()")

    print("4. submit_session_answer()")

    print("5. get_session_summary()")

    print("6. abandon_assessment_session()")

    print(
        "\nImport this module to create and manage "
        "assessment sessions."
    )
