
import sys
from pathlib import Path


# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from learning.learning_path_generator import generate_learning_path


# --------------------------------------------------
# ACTION TYPES
# --------------------------------------------------

ACTION_RESUME_LEARNING = "RESUME_LEARNING"
ACTION_START_LEARNING = "START_LEARNING"
ACTION_TAKE_INITIAL_ASSESSMENT = "TAKE_INITIAL_ASSESSMENT"
ACTION_COMPLETE_ASSESSMENT = "COMPLETE_ASSESSMENT"
ACTION_REVIEW_FOUNDATIONS = "REVIEW_FOUNDATIONS"
ACTION_GUIDED_PRACTICE = "GUIDED_PRACTICE"
ACTION_PRACTICAL_APPLICATION = "PRACTICAL_APPLICATION"
ACTION_COMPLETE_PREREQUISITES = "COMPLETE_PREREQUISITES"
ACTION_ADD_ASSESSMENT_QUESTIONS = "ADD_ASSESSMENT_QUESTIONS"
ACTION_NO_ACTION = "NO_ACTION"


# --------------------------------------------------
# OBJECTIVE DECISION
# --------------------------------------------------

def decide_objective_action(objective):
    """
    Decide what the employee should do for one objective.

    Decisions are based on:
    1. Learning completion status.
    2. Prerequisite availability.
    3. Objective-level assessment evidence.

    This function does not modify the database.
    """

    learning_status = objective["status"]

    evidence = objective["assessment_evidence"]

    assessment_status = evidence["status"]

    proficiency = evidence["proficiency_level"]

    # ------------------------------------------------
    # Completed objective
    # ------------------------------------------------

    if learning_status == "Completed":

        return {
            "action_code": ACTION_NO_ACTION,
            "action": "Objective already completed.",
            "reason": (
                "The employee has completed this learning objective. "
                "Completion is preserved independently of assessment scores."
            ),
            "assessment_action": None
        }

    # ------------------------------------------------
    # Dependency cycle
    # ------------------------------------------------

    if learning_status == "Blocked - Dependency Cycle":

        return {
            "action_code": ACTION_NO_ACTION,
            "action": "Review the learning objective dependencies.",
            "reason": (
                "A dependency cycle prevents this objective "
                "from becoming available."
            ),
            "assessment_action": None
        }

    # ------------------------------------------------
    # Locked objective
    # ------------------------------------------------

    if learning_status == "Locked":

        prerequisites = objective.get(
            "incomplete_prerequisites",
            []
        )

        return {
            "action_code": ACTION_COMPLETE_PREREQUISITES,
            "action": "Complete prerequisite objectives first.",
            "reason": (
                f"This objective is locked because prerequisite "
                f"objectives are incomplete: {prerequisites}."
            ),
            "assessment_action": None
        }

    # ------------------------------------------------
    # Existing learning activity
    # ------------------------------------------------

    if learning_status == "In Progress":

        return {
            "action_code": ACTION_RESUME_LEARNING,
            "action": "Resume the existing learning activity.",
            "reason": (
                "The employee has already started this objective. "
                "Continue from the saved learning progress."
            ),
            "assessment_action": (
                "Assessment can be used to evaluate knowledge "
                "without interrupting the learning activity."
            )
        }

    # ------------------------------------------------
    # Objective is not available
    # ------------------------------------------------

    if learning_status != "Ready to Start":

        return {
            "action_code": ACTION_NO_ACTION,
            "action": "No learning action is currently available.",
            "reason": (
                f"Unrecognized learning status: {learning_status}."
            ),
            "assessment_action": None
        }

    # ------------------------------------------------
    # Ready objective: no assessment coverage
    # ------------------------------------------------

    if assessment_status == "No Assessment Coverage":

        return {
            "action_code": ACTION_START_LEARNING,
            "action": "Start the learning material.",
            "reason": (
                "The objective is available, but no assessment "
                "questions are mapped to it."
            ),
            "assessment_action": (
                "Add assessment questions for this objective "
                "so proficiency can be evaluated later."
            )
        }

    # ------------------------------------------------
    # Ready objective: assessment not attempted
    # ------------------------------------------------

    if assessment_status == "Not Assessed":

        if evidence["mapped_question_count"] > 0:

            return {
                "action_code": ACTION_TAKE_INITIAL_ASSESSMENT,
                "action": "Take an initial assessment.",
                "reason": (
                    "Assessment questions are available, but the "
                    "employee has not attempted any of them. "
                    "An initial assessment can establish a baseline."
                ),
                "assessment_action": (
                    "Use the mapped questions for this objective."
                )
            }

        return {
            "action_code": ACTION_START_LEARNING,
            "action": "Start the learning material.",
            "reason": (
                "Assessment attempts are unavailable. "
                "Begin learning before collecting assessment evidence."
            ),
            "assessment_action": (
                "Review assessment coverage for this objective."
            )
        }

    # ------------------------------------------------
    # Ready objective: insufficient assessment evidence
    # ------------------------------------------------

    if assessment_status == "Insufficient Data":

        available_questions = (
            evidence["available_unattempted_questions"]
        )

        if available_questions > 0:

            return {
                "action_code": ACTION_COMPLETE_ASSESSMENT,
                "action": "Complete additional assessment questions.",
                "reason": (
                    "The available assessment evidence is insufficient "
                    "for an objective-level proficiency decision."
                ),
                "assessment_action": (
                    f"{available_questions} unattempted mapped "
                    "question(s) are available."
                )
            }

        return {
            "action_code": ACTION_START_LEARNING,
            "action": "Continue learning and expand assessment coverage.",
            "reason": (
                "There are not enough distinct assessment questions "
                "to evaluate this objective."
            ),
            "assessment_action": (
                "Add more mapped questions to the assessment bank."
            )
        }

    # ------------------------------------------------
    # Ready objective: sufficient assessment evidence
    # ------------------------------------------------

    if assessment_status == "Evaluated":

        if proficiency == "Needs Foundation":

            return {
                "action_code": ACTION_REVIEW_FOUNDATIONS,
                "action": "Review foundational concepts.",
                "reason": (
                    "Assessment evidence indicates that foundational "
                    "knowledge needs improvement."
                ),
                "assessment_action": (
                    "Use targeted practice to address incorrect answers."
                )
            }

        if proficiency == "Developing":

            return {
                "action_code": ACTION_GUIDED_PRACTICE,
                "action": "Complete guided practice activities.",
                "reason": (
                    "Assessment evidence indicates developing knowledge. "
                    "Additional practice can strengthen understanding."
                ),
                "assessment_action": (
                    "Use practice questions and explanations "
                    "to improve consistency."
                )
            }

        if proficiency == "Assessment Proficient":

            return {
                "action_code": ACTION_PRACTICAL_APPLICATION,
                "action": "Apply the concepts in a practical exercise.",
                "reason": (
                    "Assessment evidence indicates proficiency. "
                    "Practical application can test whether the employee "
                    "can use the concepts beyond assessment questions."
                ),
                "assessment_action": (
                    "Use a practical task or scenario to reinforce "
                    "the demonstrated knowledge."
                )
            }

    # ------------------------------------------------
    # Fallback
    # ------------------------------------------------

    return {
        "action_code": ACTION_START_LEARNING,
        "action": "Start or continue the learning material.",
        "reason": (
            "The available assessment information does not match "
            "a specific adaptation rule."
        ),
        "assessment_action": (
            "Collect more assessment evidence when appropriate."
        )
    }


# --------------------------------------------------
# SELECT THE NEXT OBJECTIVE
# --------------------------------------------------

def select_next_objective(objectives):
    """
    Select the next actionable objective.

    Priority:
    1. Existing In Progress objective.
    2. First Ready to Start objective.

    Locked and Completed objectives are never selected
    as the immediate learning activity.
    """

    for objective in objectives:

        if objective["status"] == "In Progress":

            return objective

    for objective in objectives:

        if objective["status"] == "Ready to Start":

            return objective

    return None


# --------------------------------------------------
# GENERATE ADAPTIVE DECISIONS FOR ONE SKILL
# --------------------------------------------------

def generate_skill_adaptive_decisions(skill_path):
    """
    Generate objective-level decisions for one skill.
    """

    objectives = skill_path["objectives"]

    objective_decisions = []

    for objective in objectives:

        decision = decide_objective_action(objective)

        objective_decisions.append({

            "objective_id": objective["objective_id"],

            "objective_name": objective["objective_name"],

            "learning_status": objective["status"],

            "assessment_status": (
                objective["assessment_evidence"]["status"]
            ),

            "assessment_proficiency": (
                objective["assessment_evidence"]["proficiency_level"]
            ),

            "decision": decision

        })

    next_objective = select_next_objective(objectives)

    if next_objective is None:

        next_action = {
            "objective_id": None,
            "objective_name": None,
            "action_code": ACTION_NO_ACTION,
            "action": (
                "No objective is currently available for a new "
                "or continuing learning activity."
            ),
            "reason": (
                "There are no In Progress or Ready to Start objectives."
            )
        }

    else:

        selected_decision = decide_objective_action(
            next_objective
        )

        next_action = {

            "objective_id": next_objective["objective_id"],

            "objective_name": next_objective["objective_name"],

            "action_code": selected_decision["action_code"],

            "action": selected_decision["action"],

            "reason": selected_decision["reason"]

        }

    return {

        "skill_id": skill_path["skill_id"],

        "skill_name": skill_path["skill_name"],

        "overall_proficiency": skill_path["proficiency"],

        "objective_decisions": objective_decisions,

        "next_action": next_action

    }


# --------------------------------------------------
# GENERATE COMPLETE ADAPTIVE LEARNING PLAN
# --------------------------------------------------

def generate_adaptive_learning_plan(employee_id):
    """
    Generate adaptive learning decisions for an employee.

    Uses the existing personalized learning path as input.

    This module is read-only and does not:
    - Modify learning progress.
    - Change assessment scores.
    - Mark objectives completed.
    - Add or remove assessment questions.
    """

    learning_report = generate_learning_path(
        employee_id
    )

    adaptive_paths = []

    for skill_path in learning_report["learning_paths"]:

        adaptive_path = generate_skill_adaptive_decisions(
            skill_path
        )

        adaptive_paths.append(adaptive_path)

    return {

        "employee": learning_report["employee"],

        "learning_goals": learning_report["learning_goals"],

        "adaptive_learning_paths": adaptive_paths

    }


# --------------------------------------------------
# DISPLAY ADAPTIVE LEARNING PLAN
# --------------------------------------------------

def display_adaptive_learning_plan(report):

    print("\n" + "=" * 75)
    print("WORKMATE AI - ADAPTIVE LEARNING DECISION ENGINE")
    print("=" * 75)

    employee = report["employee"]

    print(f"\nEmployee: {employee['name']}")
    print(f"Job Role: {employee['job_role']}")
    print(f"Experience: {employee['experience_level']}")

    print(f"\nLearning Goals: {report['learning_goals']}")

    for skill_path in report["adaptive_learning_paths"]:

        print("\n" + "-" * 75)

        print(f"SKILL: {skill_path['skill_name']}")

        print("-" * 75)

        print("\nOBJECTIVE-LEVEL DECISIONS")

        for item in skill_path["objective_decisions"]:

            decision = item["decision"]

            print(
                f"\nObjective: {item['objective_name']}"
            )

            print(
                f"Learning Status: {item['learning_status']}"
            )

            print(
                f"Assessment Status: {item['assessment_status']}"
            )

            print(
                f"Assessment Proficiency: "
                f"{item['assessment_proficiency']}"
            )

            print(
                f"Action Code: {decision['action_code']}"
            )

            print(
                f"Recommended Action: {decision['action']}"
            )

            print(
                f"Reason: {decision['reason']}"
            )

            if decision["assessment_action"]:

                print(
                    f"Assessment Follow-up: "
                    f"{decision['assessment_action']}"
                )

        next_action = skill_path["next_action"]

        print("\n" + "-" * 75)

        print("NEXT RECOMMENDED ACTION")

        print(
            f"Objective: {next_action['objective_name']}"
        )

        print(
            f"Action Code: {next_action['action_code']}"
        )

        print(
            f"Action: {next_action['action']}"
        )

        print(
            f"Reason: {next_action['reason']}"
        )

    print("\n" + "=" * 75)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    try:

        report = generate_adaptive_learning_plan(
            employee_id=1
        )

        display_adaptive_learning_plan(report)

    except Exception as error:

        print("\nAdaptive learning generation failed:")
        print(error)
