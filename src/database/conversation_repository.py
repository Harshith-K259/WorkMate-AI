"""
WorkMate AI - Persistent Chat Conversation Repository

Stores separate Company Knowledge and Technical Mentor
conversations for each employee.
"""

import json

from src.database.database import get_connection


VALID_MODES = {"company", "technical"}


def initialize_conversation_tables():
    connection = get_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS chat_conversations (
                conversation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id INTEGER NOT NULL,
                mode TEXT NOT NULL
                    CHECK (mode IN ('company', 'technical')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (employee_id)
                    REFERENCES employees(employee_id)
                    ON DELETE CASCADE,

                UNIQUE (employee_id, mode)
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL
                    CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (conversation_id)
                    REFERENCES chat_conversations(conversation_id)
                    ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation
            ON chat_messages(conversation_id, message_id)
        """)

        connection.commit()

    finally:
        connection.close()


def get_conversation(employee_id, mode):
    if mode not in VALID_MODES:
        raise ValueError("Invalid conversation mode.")

    initialize_conversation_tables()

    connection = get_connection()

    try:
        conversation = connection.execute("""
            SELECT conversation_id
            FROM chat_conversations
            WHERE employee_id = ? AND mode = ?
        """, (employee_id, mode)).fetchone()

        if conversation is None:
            return {
                "conversation_id": None,
                "mode": mode,
                "messages": []
            }

        rows = connection.execute("""
            SELECT message_id, role, content,
                   metadata_json, created_at
            FROM chat_messages
            WHERE conversation_id = ?
            ORDER BY message_id
        """, (conversation["conversation_id"],)).fetchall()

        messages = []

        for row in rows:
            try:
                metadata = json.loads(row["metadata_json"])
            except (TypeError, json.JSONDecodeError):
                metadata = {}

            messages.append({
                "message_id": row["message_id"],
                "role": row["role"],
                "content": row["content"],
                "metadata": metadata,
                "created_at": row["created_at"]
            })

        return {
            "conversation_id": conversation["conversation_id"],
            "mode": mode,
            "messages": messages
        }

    finally:
        connection.close()


def save_exchange(
    employee_id,
    mode,
    question,
    answer,
    metadata=None
):
    if mode not in VALID_MODES:
        raise ValueError("Invalid conversation mode.")

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not answer or not answer.strip():
        raise ValueError("Answer cannot be empty.")

    initialize_conversation_tables()

    connection = get_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")

        connection.execute("""
            INSERT OR IGNORE INTO chat_conversations (
                employee_id,
                mode
            )
            VALUES (?, ?)
        """, (employee_id, mode))

        conversation = connection.execute("""
            SELECT conversation_id
            FROM chat_conversations
            WHERE employee_id = ? AND mode = ?
        """, (employee_id, mode)).fetchone()

        conversation_id = conversation["conversation_id"]

        connection.execute("""
            INSERT INTO chat_messages (
                conversation_id,
                role,
                content
            )
            VALUES (?, 'user', ?)
        """, (conversation_id, question.strip()))

        connection.execute("""
            INSERT INTO chat_messages (
                conversation_id,
                role,
                content,
                metadata_json
            )
            VALUES (?, 'assistant', ?, ?)
        """, (
            conversation_id,
            answer.strip(),
            json.dumps(metadata or {})
        ))

        connection.execute("""
            UPDATE chat_conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE conversation_id = ?
        """, (conversation_id,))

        connection.commit()

        return conversation_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()