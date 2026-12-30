
"""
WorkMate AI - Adaptive Assessment Selection Engine

Responsibilities:
    1. Select questions based on employee assessment history.
    2. Begin with Beginner-level questions.
    3. Avoid repeating previously attempted questions.
    4. Calculate baseline performance using first attempts only.
    5. Adapt difficulty based on demonstrated performance.
    6. Never expose correct answers before submission.

Important:
    This module selects questions only.
    Answer evaluation remains in assessment_engine.py.
"""

import sys
from pathlib import Path


# --------------------------------------------------
# PROJECT PATHS AND IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from assessment.assessment_engine import (
    get_assessments_by_skill,
    get_employee_assessment_results,
)

from employee.employee_profile import get_employee_by_id

from employee.skill_manager import get_skill_by_id


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MIN_QUESTIONS_FOR_ADAPTATION = 3

BEGINNER_LEVEL = "Beginner"
INTERMEDIATE_LEVEL = "Intermediate"

ADVANCED_SCORE_THRESHOLD = 80
PRACTICE_SCORE_THRESHOLD = 50


# --------------------------------------------------
# 1. VALIDATE INPUTS
# --------------------------------------------------

def validate_inputs(employee_id, skill_id, question_limit):

    if (
        not isinstance(employee_id, int)
        or isinstance(employee_id, bool)
        or employee_id <= 0
    ):
        raise ValueError(
            "Employee ID must be a positive integer."
        )

    if (
        not isinstance(skill_id, int)
        or isinstance(skill_id, bool)
        or skill_id <= 0
    ):
        raise ValueError(
            "Skill ID must be a positive integer."
        )

    if (
        not isinstance(question_limit, int)
        or isinstance(question_limit, bool)
        or question_limit <= 0
    ):
        raise ValueError(
            "Question limit must be a positive integer."
        )


# --------------------------------------------------
# 2. GET FIRST ATTEMPTS FOR UNIQUE QUESTIONS
# --------------------------------------------------

def get_first_attempts(employee_id, skill_id):

    """
    Retrieves the employee's first attempt for each
    unique question belonging to the requested skill.

    Repeated attempts do not inflate baseline performance.
    """

    skill_questions = get_assessments_by_skill(
        skill_id
    )

    skill_question_ids = {
        question["assessment_id"]
        for question in skill_questions
    }

    all_results = get_employee_assessment_results(
        employee_id
    )

    first_attempts = {}

    # Results are ordered by result_id.
    # The first result for each question is retained.

    for result in all_results:

        assessment_id = result["assessment_id"]

        if assessment_id not in skill_question_ids:
            continue

        if assessment_id not in first_attempts:

            first_attempts[assessment_id] = result

    return list(first_attempts.values())


# --------------------------------------------------
# 3. CALCULATE BASELINE PERFORMANCE
# --------------------------------------------------

def calculate_baseline(first_attempts):

    """
    Calculates baseline performance from first attempts.

    Returns:
        unique_questions_attempted
        baseline_score
        adaptation_status
    """

    total_questions = len(first_attempts)

    if total_questions == 0:

        return {
            "unique_questions_attempted": 0,
            "baseline_score": None,
            "adaptation_status": "Insufficient Data",
        }

    baseline_score = sum(
        float(result["score"])
        for result in first_attempts
    ) / total_questions

    if total_questions < MIN_QUESTIONS_FOR_ADAPTATION:

        adaptation_status = "Insufficient Data"

    else:

        adaptation_status = "Sufficient Data"

    return {
        "unique_questions_attempted": total_questions,
        "baseline_score": round(baseline_score, 2),
        "adaptation_status": adaptation_status,
    }


# --------------------------------------------------
# 4. SELECT TARGET DIFFICULTY
# --------------------------------------------------

def determine_target_difficulty(baseline):

    """
    Determines which difficulty level should be selected.

    Rules:

        Insufficient evidence:
            Beginner

        Score >= 80:
            Intermediate

        Score >= 50 and < 80:
            Beginner practice

        Score < 50:
            Beginner revision
    """

    if baseline["adaptation_status"] == "Insufficient Data":

        return {
            "difficulty_level": BEGINNER_LEVEL,
            "recommendation": (
                "Complete the foundational assessment "
                "to establish baseline knowledge."
            ),
        }

    score = baseline["baseline_score"]

    if score >= ADVANCED_SCORE_THRESHOLD:

        return {
            "difficulty_level": INTERMEDIATE_LEVEL,
            "recommendation": (
                "Strong foundational performance. "
                "Progress to Intermediate questions."
            ),
        }

    if score >= PRACTICE_SCORE_THRESHOLD:

        return {
            "difficulty_level": BEGINNER_LEVEL,
            "recommendation": (
                "Continue practicing foundational concepts "
                "before progressing to a higher difficulty."
            ),
        }

    return {
        "difficulty_level": BEGINNER_LEVEL,
        "recommendation": (
            "Foundational knowledge needs improvement. "
            "Revise the learning material before attempting "
            "more difficult questions."
        ),
    }


# --------------------------------------------------
# 5. GENERATE ADAPTIVE ASSESSMENT
# --------------------------------------------------

def generate_adaptive_assessment(
    employee_id,
    skill_id,
    question_limit=3
):

    """
    Generates an employee-specific assessment.

    Previously attempted questions are excluded.

    Correct answers and explanations are never included
    in the returned question list.
    """

    validate_inputs(
        employee_id,
        skill_id,
        question_limit
    )

    # ----------------------------------------------
    # VERIFY EMPLOYEE AND SKILL
    # ----------------------------------------------

    employee = get_employee_by_id(
        employee_id
    )

    if employee is None:

        raise ValueError(
            "Employee does not exist."
        )

    skill = get_skill_by_id(
        skill_id
    )

    if skill is None:

        raise ValueError(
            "Skill does not exist."
        )

    # ----------------------------------------------
    # GET ALL QUESTIONS FOR THE SKILL
    # ----------------------------------------------

    all_questions = get_assessments_by_skill(
        skill_id
    )

    if not all_questions:

        return {
            "success": False,
            "status": "No Questions",
            "message": (
                "No assessment questions are available "
                "for this skill."
            ),
            "questions": [],
        }

    # ----------------------------------------------
    # GET FIRST ATTEMPTS
    # ----------------------------------------------

    first_attempts = get_first_attempts(
        employee_id,
        skill_id
    )

    baseline = calculate_baseline(
        first_attempts
    )

    # ----------------------------------------------
    # DETERMINE TARGET DIFFICULTY
    # ----------------------------------------------

    target = determine_target_difficulty(
        baseline
    )

    target_difficulty = target["difficulty_level"]

    # ----------------------------------------------
    # EXCLUDE PREVIOUSLY ATTEMPTED QUESTIONS
    # ----------------------------------------------

    attempted_question_ids = {
        result["assessment_id"]
        for result in get_employee_assessment_results(
            employee_id
        )
    }

    available_questions = [

        question

        for question in all_questions

        if (
            question["assessment_id"]
            not in attempted_question_ids
            and question["difficulty_level"]
            == target_difficulty
        )

    ]

    # ----------------------------------------------
    # SELECT QUESTIONS
    # ----------------------------------------------

    selected_questions = available_questions[
        :question_limit
    ]

    # Explicitly construct the employee-facing payload.
    # Do not return the database's internal answer key.

    safe_questions = [

        {
            "assessment_id": question["assessment_id"],
            "skill_id": question["skill_id"],
            "question": question["question"],
            "options": question["options"],
            "difficulty_level": question["difficulty_level"],
        }

        for question in selected_questions

    ]

    # ----------------------------------------------
    # DETERMINE RESPONSE STATUS
    # ----------------------------------------------

    if len(safe_questions) == 0:

        status = "No Questions Available"

        message = (
            f"No unattempted {target_difficulty} questions "
            "are currently available. The question bank "
            "may need additional questions."
        )

    elif len(safe_questions) < question_limit:

        status = "Partial Assessment"

        message = (
            f"Only {len(safe_questions)} unattempted "
            f"{target_difficulty} question(s) are available."
        )

    else:

        status = "Ready"

        message = (
            "Adaptive assessment generated successfully."
        )

    # ----------------------------------------------
    # RETURN ASSESSMENT
    # ----------------------------------------------

    return {

        "success": len(safe_questions) > 0,

        "status": status,

        "employee_id": employee_id,

        "employee_name": employee["name"],

        "skill_id": skill_id,

        "skill_name": skill["skill_name"],

        "adaptation_status": baseline[
            "adaptation_status"
        ],

        "unique_questions_attempted": baseline[
            "unique_questions_attempted"
        ],

        "baseline_score": baseline[
            "baseline_score"
        ],

        "target_difficulty": target_difficulty,

        "question_limit": question_limit,

        "selected_question_count": len(
            safe_questions
        ),

        "recommendation": target[
            "recommendation"
        ],

        "message": message,

        "questions": safe_questions,
    }


# --------------------------------------------------
# 6. DISPLAY ASSESSMENT
# --------------------------------------------------

def display_adaptive_assessment(result):

    print("\n" + "=" * 65)
    print("WORKMATE AI - ADAPTIVE ASSESSMENT")
    print("=" * 65)

    if not result["success"]:

        print("\nStatus:", result["status"])
        print("Message:", result["message"])

        print("\n" + "=" * 65)

        return

    print("\nEmployee:", result["employee_name"])

    print("Skill:", result["skill_name"])

    print(
        "Assessment Status:",
        result["adaptation_status"]
    )

    print(
        "Unique Questions Previously Attempted:",
        result["unique_questions_attempted"]
    )

    print(
        "Baseline Score:",
        result["baseline_score"]
    )

    print(
        "Selected Difficulty:",
        result["target_difficulty"]
    )

    print(
        "Questions Selected:",
        result["selected_question_count"]
    )

    print("\nRecommendation:")
    print(result["recommendation"])

    print("\n" + "-" * 65)
    print("ASSESSMENT QUESTIONS")
    print("-" * 65)

    for index, question in enumerate(
        result["questions"],
        start=1
    ):

        print(f"\n{index}. {question['question']}")

        print(
            "Difficulty:",
            question["difficulty_level"]
        )

        for option_index, option in enumerate(
            question["options"],
            start=1
        ):

            print(f"   {option_index}. {option}")

    print("\n" + "-" * 65)

    print("Message:", result["message"])

    print("=" * 65)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    # Alex Morgan:
    # Employee ID = 1
    #
    # Python Programming:
    # Skill ID = 1
    #
    # Machine Learning:
    # Skill ID = 2

    print("\nTesting Python Adaptive Assessment")

    python_assessment = generate_adaptive_assessment(
        employee_id=1,
        skill_id=1,
        question_limit=3
    )

    display_adaptive_assessment(
        python_assessment
    )

    print("\nTesting Machine Learning Adaptive Assessment")

    ml_assessment = generate_adaptive_assessment(
        employee_id=1,
        skill_id=2,
        question_limit=3
    )

    display_adaptive_assessment(
        ml_assessment
    )
