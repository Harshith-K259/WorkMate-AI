
"""
WorkMate AI - Database Setup

Purpose:
    Creates and initializes the SQLite database for the
    Adaptive Employee Mentoring and Learning Engine.

Database:
    data/workmate.db

Important:
    This database is separate from the existing ChromaDB
    knowledge base.

    Existing records are preserved.
    New tables are created using safe migrations.
"""

import sqlite3
from pathlib import Path


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

DATABASE_PATH = DATA_DIR / "workmate.db"


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_connection():
    """
    Creates and returns a connection to the WorkMate AI
    SQLite database.

    Foreign key support is enabled for every connection.
    """

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


# --------------------------------------------------
# DATABASE SCHEMA HELPERS
# --------------------------------------------------

def get_existing_columns(cursor, table_name):
    """
    Returns the existing column names of a table.

    Used for safe database migrations.
    """

    cursor.execute(f"PRAGMA table_info({table_name})")

    return {
        row["name"]
        for row in cursor.fetchall()
    }


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

def initialize_database():
    """
    Creates all tables required by WorkMate AI.

    Existing tables and records are preserved.

    Tables:
        1. employees
        2. skills
        3. learning_objectives
        4. assessments
        5. assessment_results
        6. learning_progress
        7. assessment_sessions
        8. assessment_session_questions
        9. assessment_objective_mappings
    """

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # ------------------------------------------
        # 1. EMPLOYEES TABLE
        # ------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS employees (

                employee_id INTEGER PRIMARY KEY AUTOINCREMENT,

                name TEXT NOT NULL,

                email TEXT NOT NULL UNIQUE,

                job_role TEXT NOT NULL,

                experience_level TEXT NOT NULL
                    CHECK (
                        experience_level IN (
                            'Beginner',
                            'Intermediate',
                            'Advanced'
                        )
                    ),

                learning_goals TEXT NOT NULL DEFAULT '[]',

                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP

            )
        """)

        # ------------------------------------------
        # 2. SKILLS TABLE
        # ------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS skills (

                skill_id INTEGER PRIMARY KEY AUTOINCREMENT,

                skill_name TEXT NOT NULL UNIQUE,

                description TEXT,

                category TEXT NOT NULL,

                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP

            )
        """)

        # ------------------------------------------
        # 3. LEARNING OBJECTIVES TABLE
        # ------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learning_objectives (

                objective_id INTEGER PRIMARY KEY AUTOINCREMENT,

                skill_id INTEGER NOT NULL,

                objective_name TEXT NOT NULL,

                description TEXT,

                difficulty_level TEXT NOT NULL
                    CHECK (
                        difficulty_level IN (
                            'Beginner',
                            'Intermediate',
                            'Advanced'
                        )
                    ),

                prerequisites TEXT NOT NULL DEFAULT '[]',

                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (skill_id)
                    REFERENCES skills(skill_id)
                    ON DELETE RESTRICT,

                UNIQUE (skill_id, objective_name)

            )
        """)

        # ------------------------------------------
        # 4. ASSESSMENTS TABLE
        # ------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessments (

                assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,

                skill_id INTEGER NOT NULL,

                question TEXT NOT NULL,

                options TEXT NOT NULL DEFAULT '[]',

                correct_answer TEXT NOT NULL,

                explanation TEXT,

                difficulty_level TEXT NOT NULL
                    CHECK (
                        difficulty_level IN (
                            'Beginner',
                            'Intermediate',
                            'Advanced'
                        )
                    ),

                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (skill_id)
                    REFERENCES skills(skill_id)
                    ON DELETE RESTRICT

            )
        """)

        # ------------------------------------------
        # 5. ASSESSMENT RESULTS TABLE
        # ------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessment_results (

                result_id INTEGER PRIMARY KEY AUTOINCREMENT,

                employee_id INTEGER NOT NULL,

                assessment_id INTEGER NOT NULL,

                employee_answer TEXT,

                is_correct INTEGER NOT NULL
                    CHECK (is_correct IN (0, 1)),

                score REAL NOT NULL
                    CHECK (score >= 0 AND score <= 100),

                attempted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (employee_id)
                    REFERENCES employees(employee_id)
                    ON DELETE RESTRICT,

                FOREIGN KEY (assessment_id)
                    REFERENCES assessments(assessment_id)
                    ON DELETE RESTRICT

            )
        """)

        # ------------------------------------------
        # 6. LEARNING PROGRESS TABLE
        # ------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learning_progress (

                progress_id INTEGER PRIMARY KEY AUTOINCREMENT,

                employee_id INTEGER NOT NULL,

                objective_id INTEGER NOT NULL,

                proficiency_level REAL NOT NULL DEFAULT 0
                    CHECK (
                        proficiency_level >= 0
                        AND proficiency_level <= 100
                    ),

                completion_status TEXT NOT NULL DEFAULT 'Not Started'
                    CHECK (
                        completion_status IN (
                            'Not Started',
                            'In Progress',
                            'Completed'
                        )
                    ),

                last_updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (employee_id)
                    REFERENCES employees(employee_id)
                    ON DELETE RESTRICT,

                FOREIGN KEY (objective_id)
                    REFERENCES learning_objectives(objective_id)
                    ON DELETE RESTRICT,

                UNIQUE (employee_id, objective_id)

            )
        """)

        # ------------------------------------------
        # 7. ASSESSMENT SESSIONS TABLE
        # ------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessment_sessions (

                session_id INTEGER PRIMARY KEY AUTOINCREMENT,

                employee_id INTEGER NOT NULL,

                skill_id INTEGER NOT NULL,

                status TEXT NOT NULL DEFAULT 'In Progress'
                    CHECK (
                        status IN (
                            'In Progress',
                            'Completed',
                            'Abandoned'
                        )
                    ),

                target_difficulty TEXT NOT NULL
                    CHECK (
                        target_difficulty IN (
                            'Beginner',
                            'Intermediate',
                            'Advanced'
                        )
                    ),

                total_questions INTEGER NOT NULL
                    CHECK (total_questions > 0),

                correct_count INTEGER NOT NULL DEFAULT 0
                    CHECK (correct_count >= 0),

                total_score REAL NOT NULL DEFAULT 0
                    CHECK (
                        total_score >= 0
                        AND total_score <= 100
                    ),

                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                completed_at TEXT,

                FOREIGN KEY (employee_id)
                    REFERENCES employees(employee_id)
                    ON DELETE RESTRICT,

                FOREIGN KEY (skill_id)
                    REFERENCES skills(skill_id)
                    ON DELETE RESTRICT

            )
        """)

        # ------------------------------------------
        # 8. ASSESSMENT SESSION QUESTIONS TABLE
        # ------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessment_session_questions (

                session_question_id INTEGER PRIMARY KEY AUTOINCREMENT,

                session_id INTEGER NOT NULL,

                assessment_id INTEGER NOT NULL,

                question_order INTEGER NOT NULL
                    CHECK (question_order > 0),

                employee_answer TEXT,

                is_correct INTEGER
                    CHECK (
                        is_correct IS NULL
                        OR is_correct IN (0, 1)
                    ),

                score REAL
                    CHECK (
                        score IS NULL
                        OR (score >= 0 AND score <= 100)
                    ),

                result_id INTEGER UNIQUE,

                submitted_at TEXT,

                FOREIGN KEY (session_id)
                    REFERENCES assessment_sessions(session_id)
                    ON DELETE RESTRICT,

                FOREIGN KEY (assessment_id)
                    REFERENCES assessments(assessment_id)
                    ON DELETE RESTRICT,

                FOREIGN KEY (result_id)
                    REFERENCES assessment_results(result_id)
                    ON DELETE RESTRICT,

                UNIQUE (session_id, assessment_id),

                UNIQUE (session_id, question_order),

                CHECK (
                    (
                        result_id IS NULL
                        AND employee_answer IS NULL
                        AND is_correct IS NULL
                        AND score IS NULL
                        AND submitted_at IS NULL
                    )
                    OR
                    (
                        result_id IS NOT NULL
                        AND employee_answer IS NOT NULL
                        AND is_correct IS NOT NULL
                        AND score IS NOT NULL
                        AND submitted_at IS NOT NULL
                    )
                )

            )
        """)

        # ------------------------------------------
        # 9. ASSESSMENT-OBJECTIVE MAPPING TABLE
        # ------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessment_objective_mappings (

                mapping_id INTEGER PRIMARY KEY AUTOINCREMENT,

                assessment_id INTEGER NOT NULL,

                objective_id INTEGER NOT NULL,

                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (assessment_id)
                    REFERENCES assessments(assessment_id)
                    ON DELETE RESTRICT,

                FOREIGN KEY (objective_id)
                    REFERENCES learning_objectives(objective_id)
                    ON DELETE RESTRICT,

                UNIQUE (assessment_id, objective_id)

            )
        """)

        # ------------------------------------------
        # DATABASE INDEXES
        # ------------------------------------------

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_objectives_skill
            ON learning_objectives(skill_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_assessments_skill
            ON assessments(skill_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_results_employee
            ON assessment_results(employee_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_progress_employee
            ON learning_progress(employee_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_employee
            ON assessment_sessions(employee_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_status
            ON assessment_sessions(status)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_session_questions_session
            ON assessment_session_questions(session_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_assessment_objective_assessment
            ON assessment_objective_mappings(assessment_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_assessment_objective_objective
            ON assessment_objective_mappings(objective_id)
        """)

        # ------------------------------------------
        # COMMIT CHANGES
        # ------------------------------------------

        connection.commit()

        print("\nWorkMate AI database initialized successfully!")

        print(f"\nDatabase location:\n{DATABASE_PATH}")

        print("\nCreated tables:")

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """)

        tables = cursor.fetchall()

        for table in tables:
            print(f"  - {table['name']}")

        print(f"\nTotal tables: {len(tables)}")

    except sqlite3.Error as error:

        connection.rollback()

        print(f"\nDatabase initialization failed: {error}")

        raise

    finally:

        connection.close()


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    initialize_database()
