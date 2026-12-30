
import sys
import json
from pathlib import Path

# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from database.database import get_connection


# --------------------------------------------------
# DATABASE MIGRATION
# --------------------------------------------------

def ensure_progress_schema():
    """
    Add proficiency_assessed to existing databases.

    proficiency_level remains numeric (0-100).
    A value of 0 is only a placeholder when
    proficiency_assessed is 0.
    """

    connection = get_connection()

    try:

        columns = connection.execute(
            "PRAGMA table_info(learning_progress)"
        ).fetchall()

        column_names = [
            column["name"] for column in columns
        ]

        if "proficiency_assessed" not in column_names:

            connection.execute(
                """
                ALTER TABLE learning_progress
                ADD COLUMN proficiency_assessed
                INTEGER NOT NULL DEFAULT 0
                CHECK (proficiency_assessed IN (0, 1))
                """
            )

            connection.commit()

    except Exception:

        connection.rollback()
        raise

    finally:
        connection.close()


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate_employee(employee_id):

    if (
        not isinstance(employee_id, int)
        or isinstance(employee_id, bool)
        or employee_id <= 0
    ):
        raise ValueError(
            "Employee ID must be a positive integer."
        )

    connection = get_connection()

    try:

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

    finally:
        connection.close()


def get_objective(objective_id):

    if (
        not isinstance(objective_id, int)
        or isinstance(objective_id, bool)
        or objective_id <= 0
    ):
        raise ValueError(
            "Objective ID must be a positive integer."
        )

    connection = get_connection()

    try:

        objective = connection.execute(
            """
            SELECT
                objective_id,
                skill_id,
                objective_name,
                prerequisites
            FROM learning_objectives
            WHERE objective_id = ?
            """,
            (objective_id,)
        ).fetchone()

        if objective is None:

            raise ValueError(
                f"Learning objective {objective_id} does not exist."
            )

        return dict(objective)

    finally:
        connection.close()


# --------------------------------------------------
# PREREQUISITE VALIDATION
# --------------------------------------------------

def check_prerequisites(employee_id, objective_id):

    objective = get_objective(objective_id)

    try:

        prerequisites = json.loads(
            objective["prerequisites"] or "[]"
        )

    except (json.JSONDecodeError, TypeError):

        raise ValueError(
            "Invalid prerequisite data."
        )

    if not isinstance(prerequisites, list):

        raise ValueError(
            "Prerequisites must be stored as a list."
        )

    if not prerequisites:

        return {
            "eligible": True,
            "incomplete_prerequisites": []
        }

    connection = get_connection()

    try:

        incomplete = []

        for prerequisite_id in prerequisites:

            if (
                not isinstance(prerequisite_id, int)
                or isinstance(prerequisite_id, bool)
                or prerequisite_id <= 0
            ):
                raise ValueError(
                    "Invalid prerequisite objective ID."
                )

            prerequisite = connection.execute(
                """
                SELECT objective_id
                FROM learning_objectives
                WHERE objective_id = ?
                """,
                (prerequisite_id,)
            ).fetchone()

            if prerequisite is None:

                raise ValueError(
                    f"Prerequisite {prerequisite_id} does not exist."
                )

            progress = connection.execute(
                """
                SELECT completion_status
                FROM learning_progress
                WHERE employee_id = ?
                AND objective_id = ?
                """,
                (employee_id, prerequisite_id)
            ).fetchone()

            if (
                progress is None
                or str(progress["completion_status"]).strip().lower()
                not in {"completed", "complete", "done"}
            ):

                incomplete.append(prerequisite_id)

        return {
            "eligible": len(incomplete) == 0,
            "incomplete_prerequisites": incomplete
        }

    finally:
        connection.close()


# --------------------------------------------------
# START LEARNING OBJECTIVE
# --------------------------------------------------

def start_learning_objective(employee_id, objective_id):

    ensure_progress_schema()
    validate_employee(employee_id)

    objective = get_objective(objective_id)

    prerequisite_check = check_prerequisites(
        employee_id,
        objective_id
    )

    if not prerequisite_check["eligible"]:

        return {
            "success": False,
            "message": "This objective is locked.",
            "incomplete_prerequisites":
                prerequisite_check["incomplete_prerequisites"]
        }

    connection = get_connection()

    try:

        existing = connection.execute(
            """
            SELECT completion_status
            FROM learning_progress
            WHERE employee_id = ?
            AND objective_id = ?
            """,
            (employee_id, objective_id)
        ).fetchone()

        if existing:

            status = str(
                existing["completion_status"]
            ).strip().lower()

            if status in {"completed", "complete", "done"}:

                return {
                    "success": False,
                    "message": "This objective is already completed.",
                    "objective_id": objective_id
                }

            if status == "in progress":

                return {
                    "success": True,
                    "message": "This objective is already in progress.",
                    "objective_id": objective_id,
                    "objective_name": objective["objective_name"]
                }

        connection.execute(
            """
            INSERT INTO learning_progress (
                employee_id,
                objective_id,
                proficiency_level,
                completion_status,
                last_updated,
                proficiency_assessed
            )
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP, ?)

            ON CONFLICT(employee_id, objective_id)
            DO UPDATE SET
                completion_status = 'In Progress',
                last_updated = CURRENT_TIMESTAMP
            """,
            (
                employee_id,
                objective_id,
                0.0,
                "In Progress",
                0
            )
        )

        connection.commit()

        return {
            "success": True,
            "message": "Learning objective started successfully.",
            "objective_id": objective_id,
            "objective_name": objective["objective_name"],
            "proficiency_level": None,
            "proficiency_status": "Not Assessed",
            "completion_status": "In Progress"
        }

    except Exception:

        connection.rollback()
        raise

    finally:
        connection.close()


# --------------------------------------------------
# COMPLETE LEARNING OBJECTIVE
# --------------------------------------------------

def complete_learning_objective(employee_id, objective_id):

    ensure_progress_schema()
    validate_employee(employee_id)

    objective = get_objective(objective_id)

    prerequisite_check = check_prerequisites(
        employee_id,
        objective_id
    )

    if not prerequisite_check["eligible"]:

        return {
            "success": False,
            "message": "Cannot complete a locked objective.",
            "incomplete_prerequisites":
                prerequisite_check["incomplete_prerequisites"]
        }

    connection = get_connection()

    try:

        existing = connection.execute(
            """
            SELECT completion_status
            FROM learning_progress
            WHERE employee_id = ?
            AND objective_id = ?
            """,
            (employee_id, objective_id)
        ).fetchone()

        if existing is None:

            return {
                "success": False,
                "message": (
                    "Start this objective before marking it completed."
                ),
                "objective_id": objective_id
            }

        if str(existing["completion_status"]).strip().lower() in {
            "completed", "complete", "done"
        }:

            return {
                "success": True,
                "message": "This objective is already completed.",
                "objective_id": objective_id
            }

        connection.execute(
            """
            UPDATE learning_progress
            SET
                completion_status = 'Completed',
                last_updated = CURRENT_TIMESTAMP
            WHERE employee_id = ?
            AND objective_id = ?
            """,
            (employee_id, objective_id)
        )

        connection.commit()

        return {
            "success": True,
            "message": "Learning objective completed successfully.",
            "objective_id": objective_id,
            "objective_name": objective["objective_name"],
            "completion_status": "Completed",
            "proficiency_status": "Not Assessed"
        }

    except Exception:

        connection.rollback()
        raise

    finally:
        connection.close()


# --------------------------------------------------
# GET EMPLOYEE LEARNING PROGRESS
# --------------------------------------------------

def get_employee_learning_progress(employee_id):

    ensure_progress_schema()
    validate_employee(employee_id)

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT
                lp.objective_id,
                lo.objective_name,
                lo.skill_id,
                s.skill_name,
                lo.difficulty_level,
                lp.proficiency_level,
                lp.proficiency_assessed,
                lp.completion_status,
                lp.last_updated
            FROM learning_progress lp
            JOIN learning_objectives lo
                ON lp.objective_id = lo.objective_id
            JOIN skills s
                ON lo.skill_id = s.skill_id
            WHERE lp.employee_id = ?
            ORDER BY lo.skill_id, lo.objective_id
            """,
            (employee_id,)
        ).fetchall()

        results = []

        for row in rows:

            item = dict(row)

            if item["proficiency_assessed"] == 0:
                item["proficiency_display"] = "Not Assessed"
            else:
                item["proficiency_display"] = (
                    f"{item['proficiency_level']}%"
                )

            results.append(item)

        return results

    finally:
        connection.close()


# --------------------------------------------------
# DISPLAY EMPLOYEE PROGRESS
# --------------------------------------------------

def display_employee_progress(employee_id):

    progress = get_employee_learning_progress(
        employee_id
    )

    print("\n" + "=" * 60)
    print("WORKMATE AI - EMPLOYEE LEARNING PROGRESS")
    print("=" * 60)

    if not progress:

        print("\nNo learning progress recorded yet.")

    for item in progress:

        print(f"\nSkill: {item['skill_name']}")
        print(f"Objective: {item['objective_name']}")
        print(f"Status: {item['completion_status']}")
        print(f"Proficiency: {item['proficiency_display']}")
        print(f"Last Updated: {item['last_updated']}")

    print("\n" + "=" * 60)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    try:

        display_employee_progress(1)

    except Exception as error:

        print("\nProgress manager error:")
        print(error)
