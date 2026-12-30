
"""
WorkMate AI - Employee Profile Management

Responsibilities:
    1. Register employees.
    2. Retrieve employee profiles.
    3. Update employee profiles.
    4. List registered employees.

Database:
    data/workmate.db
"""

import json
import re
import sys
import sqlite3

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

VALID_EXPERIENCE_LEVELS = [
    "Beginner",
    "Intermediate",
    "Advanced"
]

ALLOWED_UPDATE_FIELDS = [
    "name",
    "email",
    "job_role",
    "experience_level",
    "learning_goals"
]


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def validate_employee_data(
    name,
    email,
    job_role,
    experience_level,
    learning_goals
):
    """
    Validates employee information before database insertion.
    """

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Employee name cannot be empty.")

    if not isinstance(email, str):
        raise ValueError("Email must be a string.")

    email = email.strip().lower()

    email_pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

    if not re.match(email_pattern, email):
        raise ValueError("Please provide a valid email address.")

    if not isinstance(job_role, str) or not job_role.strip():
        raise ValueError("Job role cannot be empty.")

    if experience_level not in VALID_EXPERIENCE_LEVELS:
        raise ValueError(
            "Experience level must be Beginner, "
            "Intermediate, or Advanced."
        )

    if not isinstance(learning_goals, list):
        raise ValueError("Learning goals must be provided as a list.")

    for goal in learning_goals:

        if not isinstance(goal, str) or not goal.strip():
            raise ValueError(
                "Every learning goal must be a non-empty string."
            )

    return {
        "name": name.strip(),
        "email": email,
        "job_role": job_role.strip(),
        "experience_level": experience_level,
        "learning_goals": [
            goal.strip() for goal in learning_goals
        ]
    }


# --------------------------------------------------
# FORMAT DATABASE RECORD
# --------------------------------------------------

def format_employee(row):
    """
    Converts a SQLite employee row into a Python dictionary.

    The learning_goals JSON text is converted back into a list.
    """

    if row is None:
        return None

    employee = dict(row)

    employee["learning_goals"] = json.loads(
        employee["learning_goals"]
    )

    return employee


# --------------------------------------------------
# 1. REGISTER EMPLOYEE
# --------------------------------------------------

def register_employee(
    name,
    email,
    job_role,
    experience_level,
    learning_goals=None
):
    """
    Registers a new employee in the database.

    Returns:
        Newly created employee profile as a dictionary.
    """

    if learning_goals is None:
        learning_goals = []

    employee_data = validate_employee_data(
        name,
        email,
        job_role,
        experience_level,
        learning_goals
    )

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO employees (
                name,
                email,
                job_role,
                experience_level,
                learning_goals
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                employee_data["name"],
                employee_data["email"],
                employee_data["job_role"],
                employee_data["experience_level"],
                json.dumps(employee_data["learning_goals"])
            )
        )

        employee_id = cursor.lastrowid

        connection.commit()

        return get_employee_by_id(employee_id)

    except sqlite3.IntegrityError as error:

        connection.rollback()

        if "employees.email" in str(error):
            raise ValueError(
                "An employee with this email already exists."
            ) from error

        raise ValueError(
            f"Could not register employee: {error}"
        ) from error

    finally:

        connection.close()


# --------------------------------------------------
# 2. GET EMPLOYEE BY ID
# --------------------------------------------------

def get_employee_by_id(employee_id):
    """
    Retrieves an employee using their unique ID.
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM employees
            WHERE employee_id = ?
            """,
            (employee_id,)
        )

        row = cursor.fetchone()

        return format_employee(row)

    finally:

        connection.close()


# --------------------------------------------------
# 3. GET EMPLOYEE BY EMAIL
# --------------------------------------------------

def get_employee_by_email(email):
    """
    Retrieves an employee using their email address.
    """

    if not isinstance(email, str) or not email.strip():
        raise ValueError("Please provide a valid email address.")

    email = email.strip().lower()

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM employees
            WHERE email = ?
            """,
            (email,)
        )

        row = cursor.fetchone()

        return format_employee(row)

    finally:

        connection.close()


# --------------------------------------------------
# 4. UPDATE EMPLOYEE PROFILE
# --------------------------------------------------

def update_employee(employee_id, updates):
    """
    Updates selected employee profile fields.

    Example:
        update_employee(
            1,
            {
                "job_role": "AI Engineer",
                "learning_goals": ["Python", "Deep Learning"]
            }
        )

    Only explicitly supplied fields are updated.
    """

    if not isinstance(updates, dict) or not updates:
        raise ValueError("Updates must be a non-empty dictionary.")

    invalid_fields = [
        field
        for field in updates
        if field not in ALLOWED_UPDATE_FIELDS
    ]

    if invalid_fields:
        raise ValueError(
            f"Invalid update fields: {invalid_fields}"
        )

    current_employee = get_employee_by_id(employee_id)

    if current_employee is None:
        raise ValueError("Employee not found.")

    updated_data = {
        "name": current_employee["name"],
        "email": current_employee["email"],
        "job_role": current_employee["job_role"],
        "experience_level": current_employee["experience_level"],
        "learning_goals": current_employee["learning_goals"]
    }

    updated_data.update(updates)

    validated_data = validate_employee_data(**updated_data)

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            UPDATE employees

            SET
                name = ?,
                email = ?,
                job_role = ?,
                experience_level = ?,
                learning_goals = ?,
                updated_at = CURRENT_TIMESTAMP

            WHERE employee_id = ?
            """,
            (
                validated_data["name"],
                validated_data["email"],
                validated_data["job_role"],
                validated_data["experience_level"],
                json.dumps(validated_data["learning_goals"]),
                employee_id
            )
        )

        connection.commit()

        return get_employee_by_id(employee_id)

    except sqlite3.IntegrityError as error:

        connection.rollback()

        if "employees.email" in str(error):
            raise ValueError(
                "Another employee already uses this email."
            ) from error

        raise ValueError(
            f"Could not update employee: {error}"
        ) from error

    finally:

        connection.close()


# --------------------------------------------------
# 5. LIST ALL EMPLOYEES
# --------------------------------------------------

def get_all_employees():
    """
    Retrieves all registered employee profiles.
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM employees
            ORDER BY employee_id
            """
        )

        rows = cursor.fetchall()

        return [
            format_employee(row)
            for row in rows
        ]

    finally:

        connection.close()


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\nWorkMate AI - Employee Profile Module")

    employees = get_all_employees()

    print("\nDatabase connection successful.")

    print(f"Registered employees: {len(employees)}")

    print("\nAvailable operations:")
    print("1. Register employee")
    print("2. Retrieve employee by ID")
    print("3. Retrieve employee by email")
    print("4. Update employee")
    print("5. List all employees")
