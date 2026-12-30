
import sys
from pathlib import Path


# ============================================================
# PROJECT PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


from src.database.database import get_connection


# ============================================================
# EVALUATION CONFIGURATION
# ============================================================

MIN_QUESTIONS_FOR_PROFICIENCY = 2

PROFICIENCY_THRESHOLDS = {
    "ASSESSMENT_PROFICIENT": 80,
    "DEVELOPING": 50,
}


# ============================================================
# VALIDATION
# ============================================================

def validate_inputs(employee_id, skill_id=None, min_questions=None):

    if (
        not isinstance(employee_id, int)
        or isinstance(employee_id, bool)
        or employee_id <= 0
    ):
        raise ValueError("Employee ID must be a positive integer.")

    if skill_id is not None:

        if (
            not isinstance(skill_id, int)
            or isinstance(skill_id, bool)
            or skill_id <= 0
        ):
            raise ValueError("Skill ID must be a positive integer.")

    if min_questions is not None:

        if (
            not isinstance(min_questions, int)
            or isinstance(min_questions, bool)
            or min_questions <= 0
        ):
            raise ValueError(
                "Minimum questions must be a positive integer."
            )


# ============================================================
# PROFICIENCY CLASSIFICATION
# ============================================================

def classify_proficiency(score):

    if score >= PROFICIENCY_THRESHOLDS["ASSESSMENT_PROFICIENT"]:
        return "Assessment Proficient"

    if score >= PROFICIENCY_THRESHOLDS["DEVELOPING"]:
        return "Developing"

    return "Needs Foundation"


# ============================================================
# FETCH FIRST ATTEMPTS
# ============================================================

def get_first_attempts(cursor, employee_id):

    rows = cursor.execute(
        """
        SELECT
            ar.result_id,
            ar.employee_id,
            ar.assessment_id,
            ar.employee_answer,
            ar.is_correct,
            ar.score,
            ar.attempted_at
        FROM assessment_results AS ar
        WHERE ar.employee_id = ?
        ORDER BY ar.result_id ASC
        """,
        (employee_id,)
    ).fetchall()

    first_attempts = {}

    for row in rows:

        assessment_id = row["assessment_id"]

        # Keep only the earliest saved attempt for each question.
        if assessment_id not in first_attempts:

            first_attempts[assessment_id] = {
                "result_id": row["result_id"],
                "assessment_id": assessment_id,
                "employee_answer": row["employee_answer"],
                "is_correct": bool(row["is_correct"]),
                "score": float(row["score"]),
                "attempted_at": row["attempted_at"],
            }

    return first_attempts


# ============================================================
# EVALUATE ONE OBJECTIVE
# ============================================================

def evaluate_single_objective(
    objective,
    mapped_assessments,
    first_attempts,
    min_questions
):

    mapped_question_count = len(mapped_assessments)

    objective_attempts = []

    for assessment in mapped_assessments:

        assessment_id = assessment["assessment_id"]

        if assessment_id in first_attempts:

            attempt = first_attempts[assessment_id].copy()

            attempt["question"] = assessment["question"]
            attempt["difficulty_level"] = assessment["difficulty_level"]

            objective_attempts.append(attempt)

    attempted_question_count = len(objective_attempts)

    available_unattempted_questions = (
        mapped_question_count - attempted_question_count
    )

    additional_questions_needed = max(
        0,
        min_questions - attempted_question_count
    )

    additional_questions_to_add = max(
        0,
        min_questions - mapped_question_count
    )

    # --------------------------------------------------------
    # No assessment coverage
    # --------------------------------------------------------

    if mapped_question_count == 0:

        return {
            "objective_id": objective["objective_id"],
            "objective_name": objective["objective_name"],
            "skill_id": objective["skill_id"],
            "skill_name": objective["skill_name"],
            "difficulty_level": objective["difficulty_level"],
            "status": "No Assessment Coverage",
            "proficiency_level": "Not Evaluated",
            "average_score": None,
            "mapped_question_count": 0,
            "attempted_question_count": 0,
            "minimum_questions_required": min_questions,
            "additional_questions_needed": min_questions,
            "available_unattempted_questions": 0,
            "additional_questions_to_add": min_questions,
            "first_attempts": [],
        }

    # --------------------------------------------------------
    # No attempts yet
    # --------------------------------------------------------

    if attempted_question_count == 0:

        return {
            "objective_id": objective["objective_id"],
            "objective_name": objective["objective_name"],
            "skill_id": objective["skill_id"],
            "skill_name": objective["skill_name"],
            "difficulty_level": objective["difficulty_level"],
            "status": "Not Assessed",
            "proficiency_level": "Not Evaluated",
            "average_score": None,
            "mapped_question_count": mapped_question_count,
            "attempted_question_count": 0,
            "minimum_questions_required": min_questions,
            "additional_questions_needed": min_questions,
            "available_unattempted_questions": (
                available_unattempted_questions
            ),
            "additional_questions_to_add": (
                additional_questions_to_add
            ),
            "first_attempts": [],
        }

    # --------------------------------------------------------
    # Calculate observed average score
    # --------------------------------------------------------

    average_score = round(
        sum(attempt["score"] for attempt in objective_attempts)
        / attempted_question_count,
        2
    )

    # --------------------------------------------------------
    # Insufficient evidence
    # --------------------------------------------------------

    if attempted_question_count < min_questions:

        return {
            "objective_id": objective["objective_id"],
            "objective_name": objective["objective_name"],
            "skill_id": objective["skill_id"],
            "skill_name": objective["skill_name"],
            "difficulty_level": objective["difficulty_level"],
            "status": "Insufficient Data",
            "proficiency_level": "Not Evaluated",
            "average_score": average_score,
            "mapped_question_count": mapped_question_count,
            "attempted_question_count": attempted_question_count,
            "minimum_questions_required": min_questions,
            "additional_questions_needed": additional_questions_needed,
            "available_unattempted_questions": (
                available_unattempted_questions
            ),
            "additional_questions_to_add": (
                additional_questions_to_add
            ),
            "first_attempts": objective_attempts,
        }

    # --------------------------------------------------------
    # Sufficient evidence for preliminary classification
    # --------------------------------------------------------

    proficiency_level = classify_proficiency(average_score)

    return {
        "objective_id": objective["objective_id"],
        "objective_name": objective["objective_name"],
        "skill_id": objective["skill_id"],
        "skill_name": objective["skill_name"],
        "difficulty_level": objective["difficulty_level"],
        "status": "Evaluated",
        "proficiency_level": proficiency_level,
        "average_score": average_score,
        "mapped_question_count": mapped_question_count,
        "attempted_question_count": attempted_question_count,
        "minimum_questions_required": min_questions,
        "additional_questions_needed": 0,
        "available_unattempted_questions": (
            available_unattempted_questions
        ),
        "additional_questions_to_add": (
            additional_questions_to_add
        ),
        "first_attempts": objective_attempts,
    }


# ============================================================
# MAIN OBJECTIVE-LEVEL EVALUATOR
# ============================================================

def evaluate_objective_proficiency(
    employee_id,
    skill_id=None,
    min_questions=MIN_QUESTIONS_FOR_PROFICIENCY
):

    validate_inputs(employee_id, skill_id, min_questions)

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # ----------------------------------------------------
        # Verify employee
        # ----------------------------------------------------

        employee = cursor.execute(
            """
            SELECT employee_id, name, job_role
            FROM employees
            WHERE employee_id = ?
            """,
            (employee_id,)
        ).fetchone()

        if employee is None:

            raise ValueError(
                f"Employee ID {employee_id} does not exist."
            )

        # ----------------------------------------------------
        # Retrieve learning objectives
        # ----------------------------------------------------

        objective_query = """
            SELECT
                o.objective_id,
                o.skill_id,
                o.objective_name,
                o.difficulty_level,
                s.skill_name
            FROM learning_objectives AS o
            JOIN skills AS s
                ON o.skill_id = s.skill_id
        """

        parameters = []

        if skill_id is not None:

            objective_query += " WHERE o.skill_id = ?"
            parameters.append(skill_id)

            skill_exists = cursor.execute(
                """
                SELECT skill_id
                FROM skills
                WHERE skill_id = ?
                """,
                (skill_id,)
            ).fetchone()

            if skill_exists is None:

                raise ValueError(
                    f"Skill ID {skill_id} does not exist."
                )

        objective_query += """
            ORDER BY o.skill_id, o.objective_id
        """

        objectives = cursor.execute(
            objective_query,
            parameters
        ).fetchall()

        # ----------------------------------------------------
        # Retrieve objective-question mappings
        # ----------------------------------------------------

        mapping_rows = cursor.execute(
            """
            SELECT
                m.objective_id,
                a.assessment_id,
                a.question,
                a.difficulty_level
            FROM assessment_objective_mappings AS m
            JOIN assessments AS a
                ON m.assessment_id = a.assessment_id
            ORDER BY m.objective_id, a.assessment_id
            """
        ).fetchall()

        mapped_assessments = {}

        for row in mapping_rows:

            objective_id = row["objective_id"]

            mapped_assessments.setdefault(
                objective_id,
                []
            ).append({
                "assessment_id": row["assessment_id"],
                "question": row["question"],
                "difficulty_level": row["difficulty_level"],
            })

        # ----------------------------------------------------
        # Retrieve first attempts
        # ----------------------------------------------------

        first_attempts = get_first_attempts(
            cursor,
            employee_id
        )

        # ----------------------------------------------------
        # Evaluate every objective independently
        # ----------------------------------------------------

        results = []

        for objective in objectives:

            objective_data = {
                "objective_id": objective["objective_id"],
                "objective_name": objective["objective_name"],
                "skill_id": objective["skill_id"],
                "skill_name": objective["skill_name"],
                "difficulty_level": objective["difficulty_level"],
            }

            objective_result = evaluate_single_objective(
                objective=objective_data,
                mapped_assessments=mapped_assessments.get(
                    objective["objective_id"],
                    []
                ),
                first_attempts=first_attempts,
                min_questions=min_questions
            )

            results.append(objective_result)

        return {
            "employee_id": employee["employee_id"],
            "employee_name": employee["name"],
            "job_role": employee["job_role"],
            "minimum_questions_required": min_questions,
            "total_objectives": len(results),
            "objectives": results,
        }

    finally:

        connection.close()


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_objective_proficiency(result):

    print("\n" + "=" * 75)
    print("WORKMATE AI - OBJECTIVE-LEVEL PROFICIENCY EVALUATION")
    print("=" * 75)

    print(f"\nEmployee: {result['employee_name']}")
    print(f"Employee ID: {result['employee_id']}")
    print(f"Job Role: {result['job_role']}")

    print(
        "\nMinimum distinct questions required: "
        f"{result['minimum_questions_required']}"
    )

    print("\n" + "-" * 75)

    for objective in result["objectives"]:

        print(
            f"\nObjective ID: {objective['objective_id']}"
            f"\nObjective: {objective['objective_name']}"
            f"\nSkill: {objective['skill_name']}"
            f"\nDifficulty: {objective['difficulty_level']}"
            f"\nStatus: {objective['status']}"
            f"\nProficiency: {objective['proficiency_level']}"
        )

        if objective["average_score"] is not None:

            print(
                f"Observed First-Attempt Average: "
                f"{objective['average_score']}%"
            )

        print(
            f"Mapped Questions: "
            f"{objective['mapped_question_count']}"
        )

        print(
            f"Attempted Unique Questions: "
            f"{objective['attempted_question_count']}"
        )

        print(
            f"Additional Questions Needed: "
            f"{objective['additional_questions_needed']}"
        )

        if objective["additional_questions_to_add"] > 0:

            print(
                "Additional Questions To Add To Bank: "
                f"{objective['additional_questions_to_add']}"
            )

        for attempt in objective["first_attempts"]:

            print(
                f"  - Assessment {attempt['assessment_id']}: "
                f"{'Correct' if attempt['is_correct'] else 'Incorrect'} "
                f"({attempt['score']}%)"
            )

        print("-" * 75)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    result = evaluate_objective_proficiency(
        employee_id=1
    )

    display_objective_proficiency(result)
