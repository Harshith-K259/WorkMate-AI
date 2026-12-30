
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
# ASSESSMENT TO LEARNING OBJECTIVE MAPPINGS
# ============================================================

ASSESSMENT_OBJECTIVE_MAPPINGS = [

    # Python Programming - Skill ID 1

    (1, 1),
    (2, 2),
    (3, 1),
    (4, 2),
    (5, 1),

    # Machine Learning - Skill ID 2

    (6, 4),
    (7, 4),
    (8, 5),
    (9, 7),
    (10, 7),
]


# ============================================================
# VALIDATION
# ============================================================

def validate_mappings(cursor):

    for assessment_id, objective_id in ASSESSMENT_OBJECTIVE_MAPPINGS:

        assessment = cursor.execute(
            """
            SELECT assessment_id, skill_id, question
            FROM assessments
            WHERE assessment_id = ?
            """,
            (assessment_id,)
        ).fetchone()

        if assessment is None:
            raise ValueError(
                f"Assessment ID {assessment_id} does not exist."
            )

        objective = cursor.execute(
            """
            SELECT objective_id, skill_id, objective_name
            FROM learning_objectives
            WHERE objective_id = ?
            """,
            (objective_id,)
        ).fetchone()

        if objective is None:
            raise ValueError(
                f"Learning objective ID {objective_id} does not exist."
            )

        if assessment["skill_id"] != objective["skill_id"]:
            raise ValueError(
                f"Skill mismatch between assessment "
                f"{assessment_id} and objective {objective_id}."
            )


# ============================================================
# SETUP MAPPINGS
# ============================================================

def setup_assessment_objective_mappings():

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("BEGIN IMMEDIATE")

        validate_mappings(cursor)

        inserted_count = 0
        existing_count = 0

        for assessment_id, objective_id in ASSESSMENT_OBJECTIVE_MAPPINGS:

            cursor.execute(
                """
                INSERT OR IGNORE INTO assessment_objective_mappings
                (
                    assessment_id,
                    objective_id
                )
                VALUES (?, ?)
                """,
                (assessment_id, objective_id)
            )

            if cursor.rowcount == 1:
                inserted_count += 1
            else:
                existing_count += 1

        connection.commit()

        print("\n" + "=" * 65)
        print("WORKMATE AI - ASSESSMENT OBJECTIVE MAPPING SETUP")
        print("=" * 65)

        print(
            f"\nMappings configured: "
            f"{len(ASSESSMENT_OBJECTIVE_MAPPINGS)}"
        )

        print(f"New mappings inserted: {inserted_count}")
        print(f"Existing mappings skipped: {existing_count}")

        print("\n" + "-" * 65)
        print("SAVED MAPPINGS")
        print("-" * 65)

        rows = cursor.execute(
            """
            SELECT
                a.assessment_id,
                a.skill_id,
                a.question,
                o.objective_id,
                o.objective_name
            FROM assessment_objective_mappings AS m
            JOIN assessments AS a
                ON m.assessment_id = a.assessment_id
            JOIN learning_objectives AS o
                ON m.objective_id = o.objective_id
            ORDER BY a.skill_id, a.assessment_id
            """
        ).fetchall()

        for row in rows:

            print(
                f"\nAssessment ID: {row['assessment_id']}"
                f"\nQuestion: {row['question']}"
                f"\nObjective ID: {row['objective_id']}"
                f"\nObjective: {row['objective_name']}"
            )

        print("\n" + "-" * 65)
        print("OBJECTIVES WITHOUT ASSESSMENT MAPPINGS")
        print("-" * 65)

        unmapped = cursor.execute(
            """
            SELECT
                o.objective_id,
                o.objective_name,
                s.skill_name
            FROM learning_objectives AS o
            JOIN skills AS s
                ON o.skill_id = s.skill_id
            LEFT JOIN assessment_objective_mappings AS m
                ON o.objective_id = m.objective_id
            WHERE m.mapping_id IS NULL
            ORDER BY o.skill_id, o.objective_id
            """
        ).fetchall()

        if unmapped:

            for row in unmapped:

                print(
                    f"Objective {row['objective_id']}: "
                    f"{row['objective_name']} "
                    f"({row['skill_name']})"
                )

        else:
            print("All objectives have assessment mappings.")

        print("\nMapping setup completed successfully!")

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    setup_assessment_objective_mappings()
