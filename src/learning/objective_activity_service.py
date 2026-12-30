
from openrouter import OpenRouter

from src.learning.learning_path_generator import generate_learning_path
from src.learning.adaptive_learning_engine import (
    generate_skill_adaptive_decisions
)

from src.learning.progress_manager import (
    start_learning_objective
)

from src.learning.learning_activity_generator import (
    SUPPORTED_ACTIONS,
    initialize_learning_activity_tables,
    get_api_key,
    generate_activity_with_client,
    persist_generated_activity,
    retrieve_latest_activity
)


def _start_objective_progress(employee_id, objective_id):
    """Mark an eligible objective as In Progress."""

    result = start_learning_objective(
        employee_id=employee_id,
        objective_id=objective_id
    )

    if not result["success"]:
        raise ValueError(result["message"])

    return result


def generate_objective_learning_activity(employee_id, objective_id):
    """
    Generate or reuse one learning activity for the employee's
    currently recommended objective.

    Objective progress starts only after a valid activity exists.
    V6 activity validation and evaluation remain unchanged.
    """

    if (
        not isinstance(employee_id, int)
        or isinstance(employee_id, bool)
        or employee_id <= 0
    ):
        raise ValueError("Employee ID must be a positive integer.")

    if (
        not isinstance(objective_id, int)
        or isinstance(objective_id, bool)
        or objective_id <= 0
    ):
        raise ValueError("Objective ID must be a positive integer.")

    initialize_learning_activity_tables()

    learning_report = generate_learning_path(employee_id)

    selected_skill_path = None
    selected_objective = None

    for skill_path in learning_report["learning_paths"]:
        for objective in skill_path["objectives"]:
            if objective["objective_id"] == objective_id:
                selected_skill_path = skill_path
                selected_objective = objective
                break

        if selected_objective is not None:
            break

    if selected_skill_path is None or selected_objective is None:
        raise ValueError(
            f"Learning objective with ID {objective_id} "
            "was not found for this employee."
        )

    adaptive_path = generate_skill_adaptive_decisions(
        selected_skill_path
    )

    next_action = adaptive_path["next_action"]

    recommended_objective_id = next_action.get("objective_id")

    if recommended_objective_id is None:
        raise ValueError(
            "There is no available learning objective for this skill."
        )

    if recommended_objective_id != objective_id:
        raise ValueError(
            "This objective is not currently recommended. "
            f"Complete the recommended objective "
            f"'{next_action.get('objective_name', 'first')}' first."
        )

    action_code = next_action["action_code"]

    if action_code not in SUPPORTED_ACTIONS:
        return {
            "skill_id": selected_skill_path["skill_id"],
            "skill_name": selected_skill_path["skill_name"],
            "objective_id": objective_id,
            "objective_name": selected_objective["objective_name"],
            "learning_status": selected_objective["status"],
            "action_code": action_code,
            "recommended_action": next_action["action"],
            "status": "Action Required",
            "activity": None,
            "message": (
                "The adaptive learning system recommends an "
                "assessment or prerequisite workflow before "
                "generating a new lesson."
            )
        }

    # REUSE THE LATEST ACTIVE ACTIVITY
    # --------------------------------

    existing_activity = retrieve_latest_activity(
        employee_id=employee_id,
        objective_id=objective_id
    )

    if existing_activity is not None:

        _start_objective_progress(
            employee_id,
            objective_id
        )

        return {
            "skill_id": selected_skill_path["skill_id"],
            "skill_name": selected_skill_path["skill_name"],
            "objective_id": objective_id,
            "objective_name": selected_objective["objective_name"],
            "learning_status": "In Progress",
            "action_code": action_code,
            "recommended_action": next_action["action"],
            "status": "Reused",
            "activity_id": existing_activity["activity_id"],
            "created_at": existing_activity["created_at"],
            "activity": existing_activity["activity"],
            "persistence_status": "Already Saved",
            "message": (
                "An existing active learning activity was retrieved."
            )
        }

    # GENERATE A NEW ACTIVITY
    # -----------------------

    api_key = get_api_key()

    with OpenRouter(api_key=api_key) as client:
        activity = generate_activity_with_client(
            client=client,
            employee=learning_report["employee"],
            skill_name=selected_skill_path["skill_name"],
            objective=selected_objective,
            decision=next_action
        )

    result = {
        "skill_id": selected_skill_path["skill_id"],
        "skill_name": selected_skill_path["skill_name"],
        "objective_id": objective_id,
        "objective_name": selected_objective["objective_name"],
        "learning_status": "In Progress",
        "action_code": action_code,
        "recommended_action": next_action["action"],
        "status": "Generated",
        "activity": activity,
        "message": "V6 learning activity generated and validated."
    }

    saved_result = persist_generated_activity(
        employee_id=employee_id,
        result=result
    )

    _start_objective_progress(
        employee_id,
        objective_id
    )

    return saved_result
