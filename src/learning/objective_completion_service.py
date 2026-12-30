from src.learning.learning_activity_repository import (
    get_learning_activity
)

from src.learning.practice_manager import (
    get_activity_practice_attempts
)

from src.learning.progress_manager import (
    complete_learning_objective
)


def complete_objective_from_activity(employee_id, activity_id):
    """
    Complete a learning objective only when every practice question
    has a latest attempt with an Evaluated status.

    The V6 evaluator and its scoring logic remain unchanged.
    """

    if (
        not isinstance(employee_id, int)
        or isinstance(employee_id, bool)
        or employee_id <= 0
    ):
        raise ValueError("Employee ID must be a positive integer.")

    if (
        not isinstance(activity_id, int)
        or isinstance(activity_id, bool)
        or activity_id <= 0
    ):
        raise ValueError("Activity ID must be a positive integer.")

    activity_record = get_learning_activity(
        activity_id=activity_id,
        employee_id=employee_id
    )

    if activity_record is None:
        raise ValueError(
            "Learning activity was not found for this employee."
        )

    if str(activity_record.get("activity_status", "")).strip().lower() != "active":
        raise ValueError(
            "Only an active learning activity can be completed."
        )

    objective_id = activity_record.get("objective_id")
    activity_content = activity_record.get("activity")

    if not isinstance(objective_id, int) or objective_id <= 0:
        raise ValueError(
            "The learning activity has an invalid objective ID."
        )

    if not isinstance(activity_content, dict):
        raise ValueError(
            "The learning activity content is invalid."
        )

    questions = activity_content.get("practice_questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "This activity has no valid practice questions."
        )

    attempts = get_activity_practice_attempts(
        activity_id=activity_id,
        employee_id=employee_id
    )

    # Keep the newest attempt for each question.
    latest_attempts = {}

    for attempt in attempts:
        question_index = attempt.get("question_index")
        attempt_id = attempt.get("attempt_id")

        if (
            not isinstance(question_index, int)
            or isinstance(question_index, bool)
            or not isinstance(attempt_id, int)
        ):
            continue

        existing = latest_attempts.get(question_index)

        if existing is None or attempt_id > existing["attempt_id"]:
            latest_attempts[question_index] = attempt

    incomplete_questions = []

    for question_index in range(1, len(questions) + 1):
        latest_attempt = latest_attempts.get(question_index)

        if latest_attempt is None:
            incomplete_questions.append(question_index)
            continue

        status = str(
            latest_attempt.get("evaluation_status", "")
        ).strip().lower()

        if status != "evaluated":
            incomplete_questions.append(question_index)

    if incomplete_questions:
        return {
            "success": False,
            "status": "In Progress",
            "employee_id": employee_id,
            "activity_id": activity_id,
            "objective_id": objective_id,
            "total_questions": len(questions),
            "evaluated_questions": (
                len(questions) - len(incomplete_questions)
            ),
            "incomplete_questions": incomplete_questions,
            "message": (
                "Complete and evaluate the latest attempt for every "
                "practice question before completing this objective."
            )
        }

    result = complete_learning_objective(
        employee_id=employee_id,
        objective_id=objective_id
    )

    if not result["success"]:
        raise ValueError(result["message"])

    return {
        "success": True,
        "status": "Completed",
        "employee_id": employee_id,
        "activity_id": activity_id,
        "objective_id": objective_id,
        "objective_name": result.get("objective_name"),
        "total_questions": len(questions),
        "evaluated_questions": len(questions),
        "message": result["message"],
        "proficiency_status": result.get("proficiency_status", "Not Assessed")
    }
