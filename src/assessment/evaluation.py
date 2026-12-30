
"""
WorkMate AI - Skill Proficiency and Gap Analysis

Responsibilities:
    1. Calculate an employee's baseline skill performance.
    2. Use the first attempt for each unique question.
    3. Avoid inflating baseline scores through repeated attempts.
    4. Require sufficient assessment evidence before assigning
       a proficiency level.
    5. Compare employee learning goals with the skill catalogue.

Database:
    data/workmate.db
"""

import json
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
# PROFICIENCY SETTINGS
# --------------------------------------------------

MIN_QUESTIONS_FOR_PROFICIENCY = 3

PROFICIENCY_LEVELS = {
    "Needs Foundation": (0, 49),
    "Developing": (50, 79),
    "Proficient": (80, 100)
}


# --------------------------------------------------
# VALIDATE EMPLOYEE
# --------------------------------------------------

def validate_employee_exists(employee_id):
    """
    Checks whether the employee exists in the database.
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT employee_id
            FROM employees
            WHERE employee_id = ?
            """,
            (employee_id,)
        )

        return cursor.fetchone() is not None

    finally:

        connection.close()


# --------------------------------------------------
# DETERMINE PROFICIENCY LEVEL
# --------------------------------------------------

def determine_proficiency_level(score):
    """
    Assigns a proficiency level based on the baseline score.

    This function should only be used when sufficient
    assessment evidence is available.
    """

    for level, (minimum, maximum) in PROFICIENCY_LEVELS.items():

        if minimum <= score <= maximum:
            return level

    return "Unknown"


# --------------------------------------------------
# 1. ANALYZE EMPLOYEE SKILL PROFICIENCY
# --------------------------------------------------

def analyze_skill_proficiency(
    employee_id,
    skill_id,
    min_questions=MIN_QUESTIONS_FOR_PROFICIENCY
):
    """
    Calculates baseline proficiency for one employee and skill.

    Important:
        Only the FIRST attempt for each unique assessment
        question is used.

        Repeated attempts are retained in the database but
        do not inflate the initial diagnostic score.

    Returns:
        A dictionary containing the baseline score,
        evidence count, and proficiency status.
    """

    if (
        not isinstance(employee_id, int)
        or isinstance(employee_id, bool)
        or employee_id <= 0
    ):
        raise ValueError("Employee ID must be a positive integer.")

    if (
        not isinstance(skill_id, int)
        or isinstance(skill_id, bool)
        or skill_id <= 0
    ):
        raise ValueError("Skill ID must be a positive integer.")

    if (
        not isinstance(min_questions, int)
        or isinstance(min_questions, bool)
        or min_questions < 1
    ):
        raise ValueError("Minimum question count must be positive.")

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
        # VERIFY SKILL
        # ------------------------------------------

        cursor.execute(
            """
            SELECT skill_id, skill_name
            FROM skills
            WHERE skill_id = ?
            """,
            (skill_id,)
        )

        skill = cursor.fetchone()

        if skill is None:
            raise ValueError("Skill does not exist.")

        # ------------------------------------------
        # GET FIRST ATTEMPT PER UNIQUE QUESTION
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                ar.assessment_id,
                ar.is_correct,
                ar.score,
                ar.attempted_at

            FROM assessment_results AS ar

            JOIN assessments AS a
                ON ar.assessment_id = a.assessment_id

            WHERE
                ar.employee_id = ?
                AND a.skill_id = ?
                AND ar.result_id = (
                    SELECT MIN(ar2.result_id)

                    FROM assessment_results AS ar2

                    WHERE
                        ar2.employee_id = ar.employee_id
                        AND ar2.assessment_id = ar.assessment_id
                )

            ORDER BY ar.result_id
            """,
            (employee_id, skill_id)
        )

        attempts = cursor.fetchall()

        total_questions = len(attempts)

        correct_answers = sum(
            1 for attempt in attempts
            if attempt["is_correct"] == 1
        )

        # ------------------------------------------
        # CALCULATE BASELINE SCORE
        # ------------------------------------------

        if total_questions == 0:

            baseline_score = None

        else:

            baseline_score = round(
                (correct_answers / total_questions) * 100,
                2
            )

        # ------------------------------------------
        # CHECK EVIDENCE SUFFICIENCY
        # ------------------------------------------

        if total_questions < min_questions:

            proficiency_level = None

            status = "Insufficient Data"

            remaining_questions = (
                min_questions - total_questions
            )

        else:

            proficiency_level = determine_proficiency_level(
                baseline_score
            )

            status = "Evaluated"

            remaining_questions = 0

        return {
            "employee_id": employee_id,
            "skill_id": skill_id,
            "skill_name": skill["skill_name"],
            "total_unique_questions": total_questions,
            "correct_answers": correct_answers,
            "incorrect_answers": (
                total_questions - correct_answers
            ),
            "baseline_score": baseline_score,
            "proficiency_level": proficiency_level,
            "status": status,
            "minimum_questions_required": min_questions,
            "additional_questions_needed": remaining_questions
        }

    finally:

        connection.close()


# --------------------------------------------------
# 2. ANALYZE ALL EMPLOYEE LEARNING GOALS
# --------------------------------------------------

def analyze_employee_skill_gaps(employee_id):
    """
    Compares an employee's learning goals with the central
    skill catalogue.

    Matching:
        Case-insensitive exact or containment matching.

    Goals without a matching catalogue skill are reported
    separately rather than silently ignored.

    For each matched skill, baseline proficiency is analyzed.
    """

    if (
        not isinstance(employee_id, int)
        or isinstance(employee_id, bool)
        or employee_id <= 0
    ):
        raise ValueError("Employee ID must be a positive integer.")

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # ------------------------------------------
        # RETRIEVE EMPLOYEE PROFILE
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                employee_id,
                name,
                learning_goals

            FROM employees

            WHERE employee_id = ?
            """,
            (employee_id,)
        )

        employee = cursor.fetchone()

        if employee is None:
            raise ValueError("Employee does not exist.")

        learning_goals = json.loads(
            employee["learning_goals"]
        )

        # ------------------------------------------
        # RETRIEVE CENTRAL SKILL CATALOGUE
        # ------------------------------------------

        cursor.execute(
            """
            SELECT
                skill_id,
                skill_name,
                category

            FROM skills

            ORDER BY skill_name
            """
        )

        skills = cursor.fetchall()

        matched_skills = []

        unavailable_goals = []

        # ------------------------------------------
        # MATCH LEARNING GOALS TO SKILLS
        # ------------------------------------------

        for goal in learning_goals:

            normalized_goal = goal.casefold().strip()

            matches = []

            for skill in skills:

                normalized_skill = (
                    skill["skill_name"].casefold().strip()
                )

                if (
                    normalized_goal == normalized_skill
                    or normalized_goal in normalized_skill
                    or normalized_skill in normalized_goal
                ):

                    matches.append(skill)

            if not matches:

                unavailable_goals.append(goal)

                continue

            for skill in matches:

                if not any(
                    existing["skill_id"] == skill["skill_id"]
                    for existing in matched_skills
                ):

                    matched_skills.append({
                        "skill_id": skill["skill_id"],
                        "skill_name": skill["skill_name"],
                        "category": skill["category"]
                    })

        # ------------------------------------------
        # ANALYZE MATCHED SKILLS
        # ------------------------------------------

        skill_analysis = []

        for skill in matched_skills:

            analysis = analyze_skill_proficiency(
                employee_id,
                skill["skill_id"]
            )

            skill_analysis.append(analysis)

        # ------------------------------------------
        # RETURN SKILL GAP REPORT
        # ------------------------------------------

        return {
            "employee_id": employee["employee_id"],
            "employee_name": employee["name"],
            "learning_goals": learning_goals,
            "matched_skills": skill_analysis,
            "goals_not_in_catalogue": unavailable_goals,
            "total_learning_goals": len(learning_goals),
            "matched_goal_count": len(matched_skills),
            "unavailable_goal_count": len(unavailable_goals)
        }

    finally:

        connection.close()


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\nWorkMate AI - Skill Proficiency and Gap Analysis")

    employee_id = 1

    report = analyze_employee_skill_gaps(employee_id)

    print("\nEmployee:", report["employee_name"])

    print("\nLearning Goals:", report["learning_goals"])

    print("\nMatched Skills:")

    for skill in report["matched_skills"]:

        print("\nSkill:", skill["skill_name"])

        print("Questions:", skill["total_unique_questions"])

        print("Correct:", skill["correct_answers"])

        print("Baseline Score:", skill["baseline_score"])

        print("Proficiency:", skill["proficiency_level"])

        print("Status:", skill["status"])

        print(
            "Additional Questions Needed:",
            skill["additional_questions_needed"]
        )

    print(
        "\nGoals Not Yet Available in Catalogue:",
        report["goals_not_in_catalogue"]
    )
