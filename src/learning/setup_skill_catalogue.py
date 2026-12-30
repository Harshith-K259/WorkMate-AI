
"""
WorkMate AI - Skill Catalogue Setup

Adds the Machine Learning skill and its learning objectives.
Preserves existing skills and objectives.
Safe to run more than once.
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.employee.skill_manager import (
    add_skill,
    get_skill_by_name,
    add_learning_objective,
    get_learning_objectives_by_skill,
)


def setup_machine_learning_catalogue():

    print("=" * 65)
    print("WORKMATE AI - MACHINE LEARNING SKILL CATALOGUE SETUP")
    print("=" * 65)

    # --------------------------------------------------
    # STEP 1: CREATE OR RETRIEVE MACHINE LEARNING SKILL
    # --------------------------------------------------

    skill_name = "Machine Learning"

    skill = get_skill_by_name(skill_name)

    if skill:
        print("\nMachine Learning skill already exists.")
    else:
        skill = add_skill(
            skill_name=skill_name,
            category="Artificial Intelligence",
            description=(
                "Learn machine learning concepts, data preparation, "
                "algorithms and model evaluation."
            ),
        )

        print("\nMachine Learning skill created successfully.")

    skill_id = skill["skill_id"]

    print("Skill ID:", skill_id)

    # --------------------------------------------------
    # STEP 2: RETRIEVE EXISTING OBJECTIVES
    # --------------------------------------------------

    existing_objectives = get_learning_objectives_by_skill(
        skill_id
    )

    objective_ids = {
        objective["objective_name"]: objective["objective_id"]
        for objective in existing_objectives
    }

    # --------------------------------------------------
    # STEP 3: DEFINE LEARNING OBJECTIVES
    # --------------------------------------------------

    objectives = [
        {
            "name": "Machine Learning Fundamentals",
            "difficulty": "Beginner",
            "description": (
                "Understand machine learning, its importance, "
                "applications and basic workflow."
            ),
            "prerequisites": [],
        },
        {
            "name": "Types of Machine Learning",
            "difficulty": "Beginner",
            "description": (
                "Understand supervised, unsupervised and "
                "reinforcement learning."
            ),
            "prerequisites": [
                "Machine Learning Fundamentals"
            ],
        },
        {
            "name": "Data Preparation for Machine Learning",
            "difficulty": "Beginner",
            "description": (
                "Learn data cleaning, missing value handling, "
                "encoding, scaling and train-test splitting."
            ),
            "prerequisites": [
                "Types of Machine Learning"
            ],
        },
        {
            "name": "Supervised Learning Algorithms",
            "difficulty": "Intermediate",
            "description": (
                "Understand regression and classification "
                "algorithms and their practical applications."
            ),
            "prerequisites": [
                "Data Preparation for Machine Learning"
            ],
        },
        {
            "name": "Model Evaluation",
            "difficulty": "Intermediate",
            "description": (
                "Learn how to evaluate machine learning models "
                "using appropriate performance metrics."
            ),
            "prerequisites": [
                "Supervised Learning Algorithms"
            ],
        },
    ]

    # --------------------------------------------------
    # STEP 4: CREATE OBJECTIVES IN PREREQUISITE ORDER
    # --------------------------------------------------

    for objective in objectives:

        objective_name = objective["name"]

        if objective_name in objective_ids:
            print(
                f"\nAlready exists: {objective_name}"
            )
            continue

        prerequisite_ids = []

        for prerequisite_name in objective["prerequisites"]:

            prerequisite_id = objective_ids.get(
                prerequisite_name
            )

            if prerequisite_id is None:
                raise ValueError(
                    f"Missing prerequisite: {prerequisite_name}"
                )

            prerequisite_ids.append(prerequisite_id)

        created_objective = add_learning_objective(
            skill_id=skill_id,
            objective_name=objective_name,
            difficulty_level=objective["difficulty"],
            description=objective["description"],
            prerequisites=prerequisite_ids,
        )

        objective_ids[objective_name] = (
            created_objective["objective_id"]
        )

        print(
            f"\nCreated: {objective_name}"
            f"\nObjective ID: "
            f"{created_objective['objective_id']}"
            f"\nDifficulty: {objective['difficulty']}"
            f"\nPrerequisites: {prerequisite_ids}"
        )

    # --------------------------------------------------
    # STEP 5: DISPLAY FINAL CATALOGUE
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("MACHINE LEARNING CATALOGUE")
    print("=" * 65)

    final_objectives = get_learning_objectives_by_skill(
        skill_id
    )

    for index, objective in enumerate(
        final_objectives,
        start=1
    ):
        print(f"\n{index}. {objective['objective_name']}")
        print("   ID:", objective["objective_id"])
        print("   Difficulty:", objective["difficulty_level"])
        print("   Description:", objective["description"])
        print("   Prerequisites:", objective["prerequisites"])

    print("\n" + "=" * 65)
    print("CATALOGUE SETUP COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    setup_machine_learning_catalogue()
