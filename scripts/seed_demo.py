"""
WorkMate AI - Demo Data Seeder

Creates the initial demo employee, skills, and learning objectives.
Safe to run multiple times. Existing records and employee activity
are preserved.
"""

from src.database.database import initialize_database
from src.employee.employee_profile import get_employee_by_email, register_employee
from src.employee.skill_manager import (
    add_skill,
    get_skill_by_name,
    get_learning_objectives_by_skill,
    add_learning_objective,
)


DEMO_EMPLOYEE = {
    "name": "Alex Morgan",
    "email": "alex.test@example.com",
    "job_role": "Software Developer",
    "experience_level": "Beginner",
    "learning_goals": ["Python", "Machine Learning"],
}


SKILLS = [
    {
        "name": "Python Programming",
        "category": "Programming",
        "description": (
            "Learn Python programming from fundamentals to advanced concepts."
        ),
        "objectives": [
            {
                "name": "Python Fundamentals",
                "description": "Understand basic concepts of Python.",
                "difficulty": "Beginner",
                "prerequisites": [],
            },
            {
                "name": "Python Variables and Data Types",
                "description": "Learn variables and Python data types.",
                "difficulty": "Beginner",
                "prerequisites": ["Python Fundamentals"],
            },
        ],
    },
    {
        "name": "Machine Learning",
        "category": "Artificial Intelligence",
        "description": (
            "Learn machine learning concepts, data preparation, "
            "algorithms and model evaluation."
        ),
        "objectives": [
            {
                "name": "Machine Learning Fundamentals",
                "description": (
                    "Understand machine learning, its importance, "
                    "applications and basic workflow."
                ),
                "difficulty": "Beginner",
                "prerequisites": [],
            },
            {
                "name": "Types of Machine Learning",
                "description": (
                    "Understand supervised, unsupervised and "
                    "reinforcement learning."
                ),
                "difficulty": "Beginner",
                "prerequisites": ["Machine Learning Fundamentals"],
            },
            {
                "name": "Data Preparation for Machine Learning",
                "description": (
                    "Learn data cleaning, missing value handling, "
                    "encoding, scaling and train-test splitting."
                ),
                "difficulty": "Beginner",
                "prerequisites": ["Types of Machine Learning"],
            },
            {
                "name": "Supervised Learning Algorithms",
                "description": (
                    "Understand regression and classification algorithms "
                    "and their practical applications."
                ),
                "difficulty": "Intermediate",
                "prerequisites": ["Data Preparation for Machine Learning"],
            },
            {
                "name": "Model Evaluation",
                "description": (
                    "Learn to evaluate machine learning models using "
                    "appropriate performance metrics."
                ),
                "difficulty": "Intermediate",
                "prerequisites": ["Supervised Learning Algorithms"],
            },
        ],
    },
]


def ensure_demo_employee():
    employee = get_employee_by_email(DEMO_EMPLOYEE["email"])

    if employee is not None:
        print(
            f"Reusing demo employee: {employee['name']} "
            f"(ID: {employee['employee_id']})"
        )
        return employee

    employee = register_employee(
        name=DEMO_EMPLOYEE["name"],
        email=DEMO_EMPLOYEE["email"],
        job_role=DEMO_EMPLOYEE["job_role"],
        experience_level=DEMO_EMPLOYEE["experience_level"],
        learning_goals=DEMO_EMPLOYEE["learning_goals"],
    )

    print(
        f"Created demo employee: {employee['name']} "
        f"(ID: {employee['employee_id']})"
    )
    return employee


def ensure_skill(skill_data):
    skill = get_skill_by_name(skill_data["name"])

    if skill is not None:
        print(f"Reusing skill: {skill_data['name']} (ID: {skill['skill_id']})")
        return skill

    skill = add_skill(
        skill_name=skill_data["name"],
        category=skill_data["category"],
        description=skill_data["description"],
    )

    print(f"Created skill: {skill_data['name']} (ID: {skill['skill_id']})")
    return skill


def ensure_objectives(skill, objective_definitions):
    existing = get_learning_objectives_by_skill(skill["skill_id"])

    objective_ids = {
        objective["objective_name"]: objective["objective_id"]
        for objective in existing
    }

    for definition in objective_definitions:
        name = definition["name"]

        if name in objective_ids:
            print(f"  Reusing objective: {name}")
            continue

        missing = [
            prerequisite
            for prerequisite in definition["prerequisites"]
            if prerequisite not in objective_ids
        ]

        if missing:
            raise RuntimeError(
                f"Cannot create '{name}': missing prerequisites {missing}"
            )

        prerequisite_ids = [
            objective_ids[prerequisite]
            for prerequisite in definition["prerequisites"]
        ]

        objective = add_learning_objective(
            skill_id=skill["skill_id"],
            objective_name=name,
            difficulty_level=definition["difficulty"],
            description=definition["description"],
            prerequisites=prerequisite_ids,
        )

        objective_ids[name] = objective["objective_id"]
        print(f"  Created objective: {name}")


def main():
    print("\nInitializing WorkMate AI database...")
    initialize_database()

    print("\nSetting up demo employee...")
    ensure_demo_employee()

    print("\nSetting up skills and learning objectives...")

    for skill_data in SKILLS:
        skill = ensure_skill(skill_data)
        ensure_objectives(skill, skill_data["objectives"])

    print("\nDemo data setup completed successfully.")
    print("Existing employee activity and learning progress were preserved.")


if __name__ == "__main__":
    main()
