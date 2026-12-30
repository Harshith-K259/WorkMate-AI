
"""
WorkMate AI - Assessment Question Bank Setup

Responsibilities:
    1. Add centrally maintained Python questions.
    2. Add centrally maintained Machine Learning questions.
    3. Support Beginner and Intermediate difficulty.
    4. Avoid duplicate questions when the script is rerun.
    5. Preserve existing assessment questions and results.

This script does not modify the production RAG database.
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
    add_assessment,
    get_assessments_by_skill,
)

from employee.skill_manager import get_skill_by_name


# --------------------------------------------------
# CENTRALLY MAINTAINED QUESTION BANK
# --------------------------------------------------

QUESTION_BANK = {

    "Python Programming": [

        # ------------------------------------------
        # BEGINNER QUESTIONS
        # ------------------------------------------

        {
            "question": (
                "Which data type is used to store "
                "a sequence of characters in Python?"
            ),
            "options": [
                "int",
                "str",
                "float",
                "bool",
            ],
            "correct_answer": "str",
            "difficulty_level": "Beginner",
            "explanation": (
                "The str data type stores text or "
                "a sequence of characters in Python."
            ),
        },

        {
            "question": (
                "What is the output of "
                "len([10, 20, 30, 40])?"
            ),
            "options": [
                "3",
                "4",
                "10",
                "40",
            ],
            "correct_answer": "4",
            "difficulty_level": "Beginner",
            "explanation": (
                "The len() function returns the number "
                "of elements in a collection. "
                "This list contains four elements."
            ),
        },

        # ------------------------------------------
        # INTERMEDIATE QUESTIONS
        # ------------------------------------------

        {
            "question": (
                "Which Python data structure stores "
                "values as key-value pairs?"
            ),
            "options": [
                "List",
                "Tuple",
                "Dictionary",
                "Set",
            ],
            "correct_answer": "Dictionary",
            "difficulty_level": "Intermediate",
            "explanation": (
                "A dictionary stores information as "
                "key-value pairs and allows values "
                "to be accessed using their keys."
            ),
        },

        {
            "question": (
                "What does the return statement do "
                "inside a Python function?"
            ),
            "options": [
                "Repeats the function",
                "Sends a value back to the caller",
                "Defines a variable",
                "Imports a module",
            ],
            "correct_answer": (
                "Sends a value back to the caller"
            ),
            "difficulty_level": "Intermediate",
            "explanation": (
                "The return statement ends the "
                "function execution and sends "
                "a result back to the calling code."
            ),
        },
    ],

    "Machine Learning": [

        # ------------------------------------------
        # BEGINNER QUESTIONS
        # ------------------------------------------

        {
            "question": (
                "Which type of machine learning uses "
                "labeled training data?"
            ),
            "options": [
                "Supervised Learning",
                "Unsupervised Learning",
                "Reinforcement Learning",
                "Random Learning",
            ],
            "correct_answer": "Supervised Learning",
            "difficulty_level": "Beginner",
            "explanation": (
                "Supervised learning trains models "
                "using labeled examples containing "
                "input data and expected outputs."
            ),
        },

        {
            "question": (
                "Which machine learning approach is "
                "commonly used to group similar data "
                "points without predefined labels?"
            ),
            "options": [
                "Classification",
                "Clustering",
                "Regression",
                "Supervised Learning",
            ],
            "correct_answer": "Clustering",
            "difficulty_level": "Beginner",
            "explanation": (
                "Clustering is an unsupervised learning "
                "technique that groups similar data "
                "points together."
            ),
        },

        {
            "question": (
                "Why is a dataset divided into training "
                "and testing sets?"
            ),
            "options": [
                "To increase the number of features",
                "To evaluate performance on unseen data",
                "To remove all missing values",
                "To guarantee perfect accuracy",
            ],
            "correct_answer": (
                "To evaluate performance on unseen data"
            ),
            "difficulty_level": "Beginner",
            "explanation": (
                "The training set is used to fit the model. "
                "The testing set helps evaluate how well "
                "the model performs on unseen examples."
            ),
        },

        # ------------------------------------------
        # INTERMEDIATE QUESTIONS
        # ------------------------------------------

        {
            "question": (
                "A model performs very well on training "
                "data but poorly on unseen test data. "
                "What is this problem called?"
            ),
            "options": [
                "Underfitting",
                "Overfitting",
                "Normalization",
                "Clustering",
            ],
            "correct_answer": "Overfitting",
            "difficulty_level": "Intermediate",
            "explanation": (
                "Overfitting occurs when a model learns "
                "training-specific patterns too closely "
                "and does not generalize well to unseen data."
            ),
        },

        {
            "question": (
                "Which evaluation metric measures the "
                "proportion of predicted positive cases "
                "that are actually positive?"
            ),
            "options": [
                "Recall",
                "Precision",
                "Accuracy",
                "Mean Squared Error",
            ],
            "correct_answer": "Precision",
            "difficulty_level": "Intermediate",
            "explanation": (
                "Precision is calculated as "
                "True Positives divided by "
                "True Positives plus False Positives."
            ),
        },
    ],
}


# --------------------------------------------------
# SETUP ONE SKILL'S QUESTION BANK
# --------------------------------------------------

def setup_skill_questions(skill_name, questions):

    print("\n" + "-" * 65)
    print(f"SKILL: {skill_name}")
    print("-" * 65)

    skill = get_skill_by_name(skill_name)

    if skill is None:
        raise ValueError(
            f"Skill '{skill_name}' does not exist. "
            "Create the skill before adding its questions."
        )

    skill_id = skill["skill_id"]

    print("Skill ID:", skill_id)

    existing_questions = get_assessments_by_skill(
        skill_id
    )

    existing_question_texts = {
        item["question"].strip().casefold()
        for item in existing_questions
    }

    created_count = 0
    skipped_count = 0

    for question_data in questions:

        question_text = question_data["question"]

        # ------------------------------------------
        # PREVENT DUPLICATE QUESTIONS
        # ------------------------------------------

        if question_text.strip().casefold() in existing_question_texts:

            print("\nAlready exists:", question_text)

            skipped_count += 1

            continue

        # ------------------------------------------
        # ADD QUESTION USING EXISTING ENGINE
        # ------------------------------------------

        assessment = add_assessment(
            skill_id=skill_id,
            question=question_text,
            options=question_data["options"],
            correct_answer=question_data["correct_answer"],
            difficulty_level=question_data["difficulty_level"],
            explanation=question_data["explanation"],
        )

        existing_question_texts.add(
            question_text.strip().casefold()
        )

        created_count += 1

        print("\nQuestion added successfully.")
        print("Assessment ID:", assessment["assessment_id"])
        print("Question:", question_text)
        print("Difficulty:", question_data["difficulty_level"])

    # ------------------------------------------
    # DISPLAY SKILL SUMMARY
    # ------------------------------------------

    final_questions = get_assessments_by_skill(
        skill_id
    )

    beginner_count = sum(
        1
        for item in final_questions
        if item["difficulty_level"] == "Beginner"
    )

    intermediate_count = sum(
        1
        for item in final_questions
        if item["difficulty_level"] == "Intermediate"
    )

    advanced_count = sum(
        1
        for item in final_questions
        if item["difficulty_level"] == "Advanced"
    )

    print("\nSkill Summary")
    print("Total questions:", len(final_questions))
    print("New questions added:", created_count)
    print("Existing questions skipped:", skipped_count)
    print("Beginner:", beginner_count)
    print("Intermediate:", intermediate_count)
    print("Advanced:", advanced_count)

    return {
        "skill_name": skill_name,
        "total_questions": len(final_questions),
        "created": created_count,
        "skipped": skipped_count,
        "beginner": beginner_count,
        "intermediate": intermediate_count,
        "advanced": advanced_count,
    }


# --------------------------------------------------
# MAIN SETUP
# --------------------------------------------------

def setup_assessment_bank():

    print("\n" + "=" * 65)
    print("WORKMATE AI - ASSESSMENT QUESTION BANK SETUP")
    print("=" * 65)

    summaries = []

    for skill_name, questions in QUESTION_BANK.items():

        summary = setup_skill_questions(
            skill_name,
            questions
        )

        summaries.append(summary)

    # ----------------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL ASSESSMENT QUESTION BANK SUMMARY")
    print("=" * 65)

    total_questions = 0
    total_created = 0

    for summary in summaries:

        print(f"\nSkill: {summary['skill_name']}")
        print("Total questions:", summary["total_questions"])
        print("Beginner:", summary["beginner"])
        print("Intermediate:", summary["intermediate"])
        print("Advanced:", summary["advanced"])

        total_questions += summary["total_questions"]
        total_created += summary["created"]

    print("\nTotal questions across all skills:", total_questions)
    print("New questions created in this run:", total_created)

    print("\n" + "=" * 65)
    print("ASSESSMENT QUESTION BANK SETUP COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    setup_assessment_bank()
