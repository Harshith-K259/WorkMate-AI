
import json
import sys
from pathlib import Path


# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from database.database import get_connection
from assessment.evaluation import analyze_skill_proficiency
from assessment.objective_proficiency_evaluator import (
    evaluate_objective_proficiency
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def parse_json_list(value):
    """Safely convert a JSON string into a Python list."""

    if not value:
        return []

    try:
        result = json.loads(value)

        if isinstance(result, list):
            return result

        return []

    except (json.JSONDecodeError, TypeError):
        return []


def is_completed(status):
    """Check whether an objective has been completed."""

    return str(status or "").strip().lower() in {
        "completed",
        "complete",
        "done"
    }


def is_in_progress(status):
    """Check whether an objective is already in progress."""

    return str(status or "").strip().lower() in {
        "in progress",
        "in-progress",
        "ongoing"
    }


def match_employee_goals(goals, skills):
    """
    Match employee learning goals against available skills.

    Matching is case-insensitive and uses exact or
    substring matching.
    """

    matched_skills = []
    unavailable_goals = []

    for goal in goals:

        normalized_goal = goal.strip().lower()

        if not normalized_goal:
            continue

        matches = []

        for skill in skills:

            skill_name = skill["skill_name"].strip().lower()

            if (
                normalized_goal == skill_name
                or normalized_goal in skill_name
                or skill_name in normalized_goal
            ):
                matches.append(skill)

        if matches:

            for skill in matches:

                existing_ids = [
                    item["skill_id"]
                    for item in matched_skills
                ]

                if skill["skill_id"] not in existing_ids:

                    matched_skills.append({
                        "skill_id": skill["skill_id"],
                        "skill_name": skill["skill_name"],
                        "matched_goals": [goal]
                    })

                else:

                    for item in matched_skills:

                        if item["skill_id"] == skill["skill_id"]:

                            if goal not in item["matched_goals"]:
                                item["matched_goals"].append(goal)

        else:
            unavailable_goals.append(goal)

    return matched_skills, unavailable_goals


# --------------------------------------------------
# OBJECTIVE RETRIEVAL
# --------------------------------------------------

def get_objectives_for_skill(connection, skill_id):
    """Retrieve all learning objectives for a skill."""

    rows = connection.execute(
        """
        SELECT
            objective_id,
            skill_id,
            objective_name,
            description,
            difficulty_level,
            prerequisites
        FROM learning_objectives
        WHERE skill_id = ?
        ORDER BY objective_id
        """,
        (skill_id,)
    ).fetchall()

    objectives = []

    for row in rows:

        objectives.append({
            "objective_id": row["objective_id"],
            "skill_id": row["skill_id"],
            "objective_name": row["objective_name"],
            "description": row["description"],
            "difficulty_level": row["difficulty_level"],
            "prerequisites": parse_json_list(row["prerequisites"])
        })

    return objectives


# --------------------------------------------------
# EMPLOYEE PROGRESS RETRIEVAL
# --------------------------------------------------

def get_employee_progress(connection, employee_id, objective_ids):
    """Retrieve progress records for the selected objectives."""

    if not objective_ids:
        return {}

    placeholders = ",".join("?" for _ in objective_ids)

    rows = connection.execute(
        f"""
        SELECT
            objective_id,
            proficiency_level,
            completion_status
        FROM learning_progress
        WHERE employee_id = ?
        AND objective_id IN ({placeholders})
        """,
        [employee_id] + objective_ids
    ).fetchall()

    progress = {}

    for row in rows:

        progress[row["objective_id"]] = {
            "proficiency_level": row["proficiency_level"],
            "completion_status": row["completion_status"]
        }

    return progress


# --------------------------------------------------
# OBJECTIVE ASSESSMENT EVIDENCE
# --------------------------------------------------

def get_objective_assessment_evidence(employee_id, skill_id):
    """
    Retrieve objective-level assessment evidence.

    This function is read-only. It does not update
    learning progress or assessment records.
    """

    evaluation = evaluate_objective_proficiency(
        employee_id=employee_id,
        skill_id=skill_id
    )

    evidence_lookup = {}

    for objective in evaluation["objectives"]:

        evidence_lookup[objective["objective_id"]] = {

            "status": objective["status"],

            "proficiency_level": objective["proficiency_level"],

            "average_score": objective["average_score"],

            "mapped_question_count": objective["mapped_question_count"],

            "attempted_question_count": (
                objective["attempted_question_count"]
            ),

            "minimum_questions_required": (
                objective["minimum_questions_required"]
            ),

            "additional_questions_needed": (
                objective["additional_questions_needed"]
            ),

            "available_unattempted_questions": (
                objective["available_unattempted_questions"]
            ),

            "additional_questions_to_add": (
                objective["additional_questions_to_add"]
            )
        }

    return evidence_lookup


# --------------------------------------------------
# PREREQUISITE-AWARE OBJECTIVE ORDERING
# --------------------------------------------------

def order_objectives(objectives):
    """
    Arrange objectives using prerequisite dependencies.

    Uses Kahn's topological sorting algorithm.
    """

    objective_ids = {
        objective["objective_id"]
        for objective in objectives
    }

    dependency_count = {}
    dependents = {}

    for objective in objectives:

        objective_id = objective["objective_id"]

        local_dependencies = [
            prerequisite
            for prerequisite in objective["prerequisites"]
            if prerequisite in objective_ids
        ]

        dependency_count[objective_id] = len(local_dependencies)

        for prerequisite in local_dependencies:

            dependents.setdefault(prerequisite, []).append(
                objective_id
            )

    ready = sorted([
        objective_id
        for objective_id, count in dependency_count.items()
        if count == 0
    ])

    ordered_ids = []

    while ready:

        current_id = ready.pop(0)
        ordered_ids.append(current_id)

        for dependent_id in dependents.get(current_id, []):

            dependency_count[dependent_id] -= 1

            if dependency_count[dependent_id] == 0:

                ready.append(dependent_id)
                ready.sort()

    cycle_ids = objective_ids - set(ordered_ids)

    objective_lookup = {
        objective["objective_id"]: objective
        for objective in objectives
    }

    ordered_objectives = [
        objective_lookup[objective_id]
        for objective_id in ordered_ids
    ]

    return ordered_objectives, cycle_ids


# --------------------------------------------------
# LEARNING RECOMMENDATION
# --------------------------------------------------

def generate_learning_recommendation(
    objective_status,
    incomplete_prerequisites
):
    """
    Generate a recommendation based on learning progress.

    This is separate from assessment recommendations.
    """

    if objective_status == "Completed":

        return (
            "This learning objective has already been completed."
        )

    if objective_status == "Blocked - Dependency Cycle":

        return (
            "This objective is blocked by a prerequisite dependency cycle. "
            "Review the objective catalogue configuration."
        )

    if objective_status == "Locked":

        prerequisite_text = ", ".join(
            str(item) for item in incomplete_prerequisites
        )

        return (
            "Complete the required prerequisite objective(s) first: "
            f"{prerequisite_text}. This objective cannot be started yet."
        )

    if objective_status == "In Progress":

        return (
            "Continue the learning activity already in progress. "
            "Resume from the employee's last saved learning state."
        )

    return (
        "This objective is available to start. "
        "Begin the learning material and complete its activities."
    )


# --------------------------------------------------
# ASSESSMENT RECOMMENDATION
# --------------------------------------------------

def generate_assessment_recommendation(assessment_evidence):
    """
    Generate a recommendation based on objective assessment evidence.

    Assessment evidence does not change learning completion status.
    """

    status = assessment_evidence["status"]
    proficiency = assessment_evidence["proficiency_level"]

    if status == "No Assessment Coverage":

        return (
            "No assessment questions are mapped to this objective. "
            "Add suitable questions before evaluating proficiency."
        )

    if status == "Not Assessed":

        return (
            "No assessment attempts are available. "
            "Complete an assessment to establish a baseline."
        )

    if status == "Insufficient Data":

        if assessment_evidence["available_unattempted_questions"] > 0:

            return (
                "More distinct assessment questions are needed. "
                "Use the remaining mapped questions to collect evidence."
            )

        return (
            "The current question bank does not provide enough "
            "distinct questions. Add more questions for this objective."
        )

    if proficiency == "Assessment Proficient":

        return (
            "Assessment evidence indicates proficiency. "
            "Continue following the learning path and its "
            "completion requirements."
        )

    if proficiency == "Developing":

        return (
            "The employee demonstrates developing knowledge. "
            "Recommend additional practice and explanation."
        )

    if proficiency == "Needs Foundation":

        return (
            "Foundational knowledge needs improvement. "
            "Recommend revisiting the learning material and "
            "practicing before progressing."
        )

    return "Assessment evidence is available for this objective."


# --------------------------------------------------
# GENERATE A LEARNING PATH FOR ONE SKILL
# --------------------------------------------------

def generate_skill_learning_path(
    connection,
    employee_id,
    skill
):
    """Generate a prerequisite-aware path for one skill."""

    skill_id = skill["skill_id"]

    objectives = get_objectives_for_skill(
        connection,
        skill_id
    )

    proficiency = analyze_skill_proficiency(
        employee_id,
        skill_id
    )

    if not objectives:

        return {
            "skill_id": skill_id,
            "skill_name": skill["skill_name"],
            "matched_goals": skill["matched_goals"],
            "proficiency": proficiency,
            "objectives": [],
            "recommended_next_objective": None,
            "message": "No learning objectives are available for this skill."
        }

    objective_evidence = get_objective_assessment_evidence(
        employee_id,
        skill_id
    )

    ordered_objectives, cycle_ids = order_objectives(
        objectives
    )

    objective_ids = [
        objective["objective_id"]
        for objective in objectives
    ]

    progress = get_employee_progress(
        connection,
        employee_id,
        objective_ids
    )

    learning_path = []

    # Keep separate candidates so an existing activity
    # takes priority over a new activity.
    in_progress_recommendation = None
    ready_recommendation = None

    for position, objective in enumerate(
        ordered_objectives,
        start=1
    ):

        objective_id = objective["objective_id"]

        employee_record = progress.get(
            objective_id,
            {}
        )

        completion_status = employee_record.get(
            "completion_status",
            "Not Started"
        )

        completed = is_completed(completion_status)
        currently_in_progress = is_in_progress(completion_status)

        assessment_evidence = objective_evidence.get(
            objective_id,
            {
                "status": "Not Evaluated",
                "proficiency_level": "Not Evaluated",
                "average_score": None,
                "mapped_question_count": 0,
                "attempted_question_count": 0,
                "minimum_questions_required": 2,
                "additional_questions_needed": 2,
                "available_unattempted_questions": 0,
                "additional_questions_to_add": 2
            }
        )

        incomplete_prerequisites = []

        # ------------------------------------------------
        # Determine learning status
        # ------------------------------------------------

        if completed:

            objective_status = "Completed"

        elif objective_id in cycle_ids:

            objective_status = "Blocked - Dependency Cycle"

        else:

            for prerequisite_id in objective["prerequisites"]:

                prerequisite_progress = progress.get(
                    prerequisite_id,
                    {}
                )

                prerequisite_status = prerequisite_progress.get(
                    "completion_status"
                )

                if not is_completed(prerequisite_status):

                    incomplete_prerequisites.append(
                        prerequisite_id
                    )

            if incomplete_prerequisites:

                objective_status = "Locked"

            elif currently_in_progress:

                objective_status = "In Progress"

            else:

                objective_status = "Ready to Start"

        # ------------------------------------------------
        # Build recommendation candidate
        # ------------------------------------------------

        recommendation_candidate = {

            "objective_id": objective_id,

            "objective_name": objective["objective_name"],

            "difficulty_level": objective["difficulty_level"],

            "learning_status": objective_status,

            "assessment_status": assessment_evidence["status"],

            "assessment_proficiency": (
                assessment_evidence["proficiency_level"]
            ),

            "assessment_score": assessment_evidence["average_score"]

        }

        if objective_status == "In Progress":

            if in_progress_recommendation is None:

                in_progress_recommendation = recommendation_candidate

        elif objective_status == "Ready to Start":

            if ready_recommendation is None:

                ready_recommendation = recommendation_candidate

        # ------------------------------------------------
        # Generate separate learning and assessment advice
        # ------------------------------------------------

        learning_recommendation = generate_learning_recommendation(
            objective_status,
            incomplete_prerequisites
        )

        if objective_status == "Locked":

            assessment_recommendation = (
                "Assessment evidence is informational only while "
                "this objective is locked. Complete its prerequisites "
                "before starting this learning objective."
            )

        elif objective_status == "Completed":

            assessment_recommendation = (
                "Learning objective is completed. "
                "Assessment evidence is retained separately."
            )

        else:

            assessment_recommendation = (
                generate_assessment_recommendation(
                    assessment_evidence
                )
            )

        learning_path.append({

            "sequence": position,

            "objective_id": objective_id,

            "objective_name": objective["objective_name"],

            "description": objective["description"],

            "difficulty_level": objective["difficulty_level"],

            "prerequisites": objective["prerequisites"],

            "incomplete_prerequisites": incomplete_prerequisites,

            "status": objective_status,

            "employee_completion_status": completion_status,

            "assessment_evidence": assessment_evidence,

            "learning_recommendation": learning_recommendation,

            "assessment_recommendation": assessment_recommendation

        })

    # ----------------------------------------------------
    # Prioritize existing learning activity
    # ----------------------------------------------------

    if in_progress_recommendation:

        recommended_next_objective = in_progress_recommendation

    else:

        recommended_next_objective = ready_recommendation

    # ----------------------------------------------------
    # Skill-level explanation
    # ----------------------------------------------------

    if proficiency["status"] == "Insufficient Data":

        message = (
            "Overall skill assessment evidence is insufficient. "
            "Objective-level evidence is displayed separately. "
            "The learning path continues to follow existing "
            "completion and prerequisite rules."
        )

    elif recommended_next_objective:

        if recommended_next_objective["learning_status"] == "In Progress":

            message = (
                "An existing learning activity is in progress. "
                "It is prioritized over starting a new objective. "
                "Assessment evidence remains separate from completion."
            )

        else:

            message = (
                "Learning path generated using employee goals, "
                "overall skill assessment, objective-level assessment "
                "evidence, existing progress, and objective prerequisites."
            )

    else:

        message = (
            "No currently available objective is ready to start. "
            "Check completed objectives and prerequisite dependencies."
        )

    return {

        "skill_id": skill_id,

        "skill_name": skill["skill_name"],

        "matched_goals": skill["matched_goals"],

        "proficiency": proficiency,

        "total_objectives": len(learning_path),

        "objectives": learning_path,

        "recommended_next_objective": recommended_next_objective,

        "message": message

    }


# --------------------------------------------------
# GENERATE COMPLETE EMPLOYEE LEARNING PATH
# --------------------------------------------------

def generate_learning_path(employee_id):
    """
    Generate a personalized learning roadmap using:

    1. Employee learning goals.
    2. Available skill catalogue.
    3. Overall skill-level proficiency.
    4. Objective-level assessment evidence.
    5. Learning objective prerequisites.
    6. Existing employee progress.
    """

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
            SELECT
                employee_id,
                name,
                job_role,
                experience_level,
                learning_goals
            FROM employees
            WHERE employee_id = ?
            """,
            (employee_id,)
        ).fetchone()

        if employee is None:

            raise ValueError(
                f"Employee with ID {employee_id} does not exist."
            )

        goals = parse_json_list(
            employee["learning_goals"]
        )

        skills = connection.execute(
            """
            SELECT
                skill_id,
                skill_name
            FROM skills
            ORDER BY skill_id
            """
        ).fetchall()

        available_skills = [
            {
                "skill_id": row["skill_id"],
                "skill_name": row["skill_name"]
            }
            for row in skills
        ]

        matched_skills, unavailable_goals = match_employee_goals(
            goals,
            available_skills
        )

        skill_paths = []

        for skill in matched_skills:

            skill_path = generate_skill_learning_path(
                connection,
                employee_id,
                skill
            )

            skill_paths.append(skill_path)

        return {

            "employee": {
                "employee_id": employee["employee_id"],
                "name": employee["name"],
                "job_role": employee["job_role"],
                "experience_level": employee["experience_level"]
            },

            "learning_goals": goals,

            "total_learning_goals": len(goals),

            "matched_skills": len(matched_skills),

            "unavailable_goals": unavailable_goals,

            "learning_paths": skill_paths

        }

    finally:

        connection.close()


# --------------------------------------------------
# DISPLAY LEARNING PATH
# --------------------------------------------------

def display_learning_path(report):

    print("\n" + "=" * 75)
    print("WORKMATE AI - PERSONALIZED LEARNING PATH")
    print("=" * 75)

    employee = report["employee"]

    print(f"\nEmployee: {employee['name']}")
    print(f"Job Role: {employee['job_role']}")
    print(f"Experience: {employee['experience_level']}")

    print(f"\nLearning Goals: {report['learning_goals']}")

    print("\n" + "-" * 75)
    print("GENERATED LEARNING PATHS")
    print("-" * 75)

    if not report["learning_paths"]:

        print("\nNo matching skills are currently available.")

    for skill_path in report["learning_paths"]:

        print(f"\nSkill: {skill_path['skill_name']}")

        print(
            "Overall Assessment Status:",
            skill_path["proficiency"]["status"]
        )

        print(
            "Overall Skill Proficiency:",
            skill_path["proficiency"]["proficiency_level"]
        )

        print(
            "Total Objectives:",
            skill_path["total_objectives"]
        )

        print("\nObjectives:")

        for objective in skill_path["objectives"]:

            evidence = objective["assessment_evidence"]

            print(
                f"\n{objective['sequence']}. "
                f"{objective['objective_name']}"
            )

            print(
                f"   Difficulty: {objective['difficulty_level']}"
            )

            print(
                f"   Learning Status: {objective['status']}"
            )

            print(
                f"   Description: {objective['description']}"
            )

            if objective["prerequisites"]:

                print(
                    "   Prerequisites:",
                    objective["prerequisites"]
                )

            print(
                "   Learning Recommendation:",
                objective["learning_recommendation"]
            )

            print("\n   Assessment Evidence:")

            print(
                f"   Assessment Status: {evidence['status']}"
            )

            print(
                f"   Assessment Proficiency: "
                f"{evidence['proficiency_level']}"
            )

            if evidence["average_score"] is not None:

                print(
                    f"   Observed First-Attempt Average: "
                    f"{evidence['average_score']}%"
                )

            print(
                f"   Attempted Questions: "
                f"{evidence['attempted_question_count']}/"
                f"{evidence['mapped_question_count']}"
            )

            print(
                f"   Additional Questions Needed: "
                f"{evidence['additional_questions_needed']}"
            )

            print(
                "   Assessment Recommendation:",
                objective["assessment_recommendation"]
            )

        recommended = skill_path[
            "recommended_next_objective"
        ]

        print("\nRecommended Next Objective:")

        if recommended:

            print(
                f"{recommended['objective_name']} "
                f"(Objective ID: {recommended['objective_id']})"
            )

            print(
                "Learning Status:",
                recommended["learning_status"]
            )

            print(
                "Assessment Status:",
                recommended["assessment_status"]
            )

            print(
                "Assessment Proficiency:",
                recommended["assessment_proficiency"]
            )

        else:

            print("No objective is currently ready to start.")

        print("\nExplanation:")
        print(skill_path["message"])

    if report["unavailable_goals"]:

        print("\n" + "-" * 75)
        print("GOALS NOT YET AVAILABLE IN THE SKILL CATALOGUE")
        print("-" * 75)

        for goal in report["unavailable_goals"]:

            print(f"- {goal}")

    print("\n" + "=" * 75)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    try:

        report = generate_learning_path(
            employee_id=1
        )

        display_learning_path(report)

    except Exception as error:

        print("\nLearning path generation failed:")
        print(error)
