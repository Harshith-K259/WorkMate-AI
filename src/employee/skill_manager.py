
"""
WorkMate AI - Skill Management Engine

Responsibilities:
    1. Add skills to the central skill catalogue.
    2. Retrieve skills.
    3. List available skills.
    4. Add learning objectives to skills.
    5. Retrieve learning objectives.
    6. Validate objective prerequisites.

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
# FORMAT DATABASE RECORDS
# --------------------------------------------------

def format_skill(row):
    """
    Converts a SQLite skill row into a dictionary.
    """

    if row is None:
        return None

    return dict(row)


def format_objective(row):
    """
    Converts a SQLite learning objective row into a dictionary.

    Prerequisites are stored as JSON text in SQLite.
    This function converts them back into a Python list.
    """

    if row is None:
        return None

    objective = dict(row)

    objective["prerequisites"] = json.loads(
        objective["prerequisites"]
    )

    return objective


# --------------------------------------------------
# 1. ADD A NEW SKILL
# --------------------------------------------------

def add_skill(skill_name, category, description=None):
    """
    Adds a new skill to the central skill catalogue.

    Example:
        add_skill(
            "Python Programming",
            "Programming",
            "Learn Python programming fundamentals."
        )
    """

    if not isinstance(skill_name, str) or not skill_name.strip():
        raise ValueError("Skill name cannot be empty.")

    if not isinstance(category, str) or not category.strip():
        raise ValueError("Skill category cannot be empty.")

    if description is not None and not isinstance(description, str):
        raise ValueError("Description must be a string.")

    skill_name = skill_name.strip()
    category = category.strip()

    if description is not None:
        description = description.strip() or None

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO skills (
                skill_name,
                description,
                category
            )
            VALUES (?, ?, ?)
            """,
            (
                skill_name,
                description,
                category
            )
        )

        skill_id = cursor.lastrowid

        connection.commit()

        return get_skill_by_id(skill_id)

    except sqlite3.IntegrityError as error:

        connection.rollback()

        raise ValueError(
            f"Could not add skill. It may already exist: {error}"
        ) from error

    finally:

        connection.close()


# --------------------------------------------------
# 2. GET SKILL BY ID
# --------------------------------------------------

def get_skill_by_id(skill_id):
    """
    Retrieves a skill using its unique ID.
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM skills
            WHERE skill_id = ?
            """,
            (skill_id,)
        )

        row = cursor.fetchone()

        return format_skill(row)

    finally:

        connection.close()


# --------------------------------------------------
# 3. GET SKILL BY NAME
# --------------------------------------------------

def get_skill_by_name(skill_name):
    """
    Retrieves a skill using its name.
    """

    if not isinstance(skill_name, str) or not skill_name.strip():
        raise ValueError("Skill name cannot be empty.")

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM skills
            WHERE LOWER(skill_name) = LOWER(?)
            """,
            (skill_name.strip(),)
        )

        row = cursor.fetchone()

        return format_skill(row)

    finally:

        connection.close()


# --------------------------------------------------
# 4. LIST ALL SKILLS
# --------------------------------------------------

def get_all_skills():
    """
    Retrieves every skill in the central catalogue.
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM skills
            ORDER BY category, skill_name
            """
        )

        rows = cursor.fetchall()

        return [
            format_skill(row)
            for row in rows
        ]

    finally:

        connection.close()


# --------------------------------------------------
# 5. VALIDATE LEARNING OBJECTIVE
# --------------------------------------------------

def validate_objective_data(
    skill_id,
    objective_name,
    difficulty_level,
    description,
    prerequisites
):
    """
    Validates objective information before insertion.
    """

    if not isinstance(skill_id, int) or skill_id <= 0:
        raise ValueError("Skill ID must be a positive integer.")

    if (
        not isinstance(objective_name, str)
        or not objective_name.strip()
    ):
        raise ValueError("Objective name cannot be empty.")

    if difficulty_level not in VALID_DIFFICULTY_LEVELS:
        raise ValueError(
            "Difficulty must be Beginner, Intermediate, or Advanced."
        )

    if description is not None and not isinstance(description, str):
        raise ValueError("Description must be a string.")

    if not isinstance(prerequisites, list):
        raise ValueError("Prerequisites must be provided as a list.")

    for prerequisite_id in prerequisites:

        if (
            not isinstance(prerequisite_id, int)
            or isinstance(prerequisite_id, bool)
            or prerequisite_id <= 0
        ):
            raise ValueError(
                "Every prerequisite must be a positive objective ID."
            )

    if len(prerequisites) != len(set(prerequisites)):
        raise ValueError("Duplicate prerequisites are not allowed.")

    return {
        "skill_id": skill_id,
        "objective_name": objective_name.strip(),
        "difficulty_level": difficulty_level,
        "description": description.strip() if description else None,
        "prerequisites": prerequisites
    }


# --------------------------------------------------
# 6. ADD A LEARNING OBJECTIVE
# --------------------------------------------------

def add_learning_objective(
    skill_id,
    objective_name,
    difficulty_level,
    description=None,
    prerequisites=None
):
    """
    Adds a learning objective under an existing skill.

    Prerequisites must be IDs of objectives that already exist.

    Example:
        add_learning_objective(
            skill_id=1,
            objective_name="Python Variables",
            difficulty_level="Beginner",
            description="Understand variables and data types.",
            prerequisites=[]
        )
    """

    if prerequisites is None:
        prerequisites = []

    objective_data = validate_objective_data(
        skill_id,
        objective_name,
        difficulty_level,
        description,
        prerequisites
    )

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # ------------------------------------------
        # CHECK WHETHER THE SKILL EXISTS
        # ------------------------------------------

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

        # ------------------------------------------
        # VALIDATE PREREQUISITE OBJECTIVES
        # ------------------------------------------

        for prerequisite_id in prerequisites:

            cursor.execute(
                """
                SELECT objective_id
                FROM learning_objectives
                WHERE objective_id = ?
                """,
                (prerequisite_id,)
            )

            if cursor.fetchone() is None:
                raise ValueError(
                    f"Prerequisite objective {prerequisite_id} "
                    "does not exist."
                )

        # ------------------------------------------
        # INSERT LEARNING OBJECTIVE
        # ------------------------------------------

        cursor.execute(
            """
            INSERT INTO learning_objectives (
                skill_id,
                objective_name,
                description,
                difficulty_level,
                prerequisites
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                objective_data["skill_id"],
                objective_data["objective_name"],
                objective_data["description"],
                objective_data["difficulty_level"],
                json.dumps(objective_data["prerequisites"])
            )
        )

        objective_id = cursor.lastrowid

        connection.commit()

        return get_objective_by_id(objective_id)

    except sqlite3.IntegrityError as error:

        connection.rollback()

        raise ValueError(
            f"Could not add learning objective: {error}"
        ) from error

    finally:

        connection.close()


# --------------------------------------------------
# 7. GET OBJECTIVE BY ID
# --------------------------------------------------

def get_objective_by_id(objective_id):
    """
    Retrieves a learning objective using its ID.
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM learning_objectives
            WHERE objective_id = ?
            """,
            (objective_id,)
        )

        row = cursor.fetchone()

        return format_objective(row)

    finally:

        connection.close()


# --------------------------------------------------
# 8. GET OBJECTIVES BY SKILL
# --------------------------------------------------

def get_learning_objectives_by_skill(skill_id):
    """
    Retrieves all learning objectives belonging to a skill.
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM learning_objectives
            WHERE skill_id = ?
            ORDER BY objective_id
            """,
            (skill_id,)
        )

        rows = cursor.fetchall()

        return [
            format_objective(row)
            for row in rows
        ]

    finally:

        connection.close()


# --------------------------------------------------
# 9. GET ALL LEARNING OBJECTIVES
# --------------------------------------------------

def get_all_learning_objectives():
    """
    Retrieves all learning objectives along with their
    corresponding skill names.
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                learning_objectives.*,
                skills.skill_name

            FROM learning_objectives

            JOIN skills
                ON learning_objectives.skill_id = skills.skill_id

            ORDER BY
                skills.skill_name,
                learning_objectives.objective_id
            """
        )

        rows = cursor.fetchall()

        return [
            format_objective(row)
            for row in rows
        ]

    finally:

        connection.close()


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\nWorkMate AI - Skill Management Engine")

    skills = get_all_skills()

    objectives = get_all_learning_objectives()

    print("\nDatabase connection successful.")

    print(f"Available skills: {len(skills)}")

    print(f"Learning objectives: {len(objectives)}")

    print("\nAvailable operations:")
    print("1. Add a skill")
    print("2. Retrieve a skill")
    print("3. List all skills")
    print("4. Add a learning objective")
    print("5. Retrieve objectives by skill")
    print("6. List all learning objectives")
