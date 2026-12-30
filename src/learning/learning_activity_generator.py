
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openrouter import OpenRouter


# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from learning.learning_path_generator import generate_learning_path

from learning.adaptive_learning_engine import (
    generate_skill_adaptive_decisions
)

from learning.learning_activity_repository import (
    initialize_learning_activity_tables,
    save_learning_activity,
    get_learning_activity,
    get_latest_learning_activity,
    get_employee_learning_activities
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "nvidia/nemotron-3.5-lightning:free"

MAX_COMPLETION_TOKENS = 6000

EXPECTED_PRACTICE_QUESTION_COUNT = 3
EXPECTED_RUBRIC_TOTAL = 100

ESSENTIAL_MARKS_WITH_OPTIONAL = 80
OPTIONAL_MARKS_WITH_OPTIONAL = 20

MAX_ESSENTIAL_CRITERIA = 3
MAX_OPTIONAL_CRITERIA = 2

MAX_EVIDENCE_REQUIREMENTS = 3
MAX_EXCLUSIONS = 4

SUPPORTED_ACTIONS = {
    "START_LEARNING",
    "RESUME_LEARNING",
    "REVIEW_FOUNDATIONS",
    "GUIDED_PRACTICE",
    "PRACTICAL_APPLICATION"
}


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

def get_api_key():
    """Load and validate the OpenRouter API key."""

    load_dotenv(dotenv_path=BASE_DIR / ".env")

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY was not found. "
            "Check your project's .env file."
        )

    return api_key


# --------------------------------------------------
# TEXT HELPERS
# --------------------------------------------------

def normalize_text(value):
    return " ".join(value.casefold().split())


def validate_string_list(
    activity,
    field,
    minimum,
    maximum=None
):
    value = activity.get(field)

    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list.")

    if len(value) < minimum:
        raise ValueError(
            f"{field} must contain at least {minimum} items."
        )

    if maximum is not None and len(value) > maximum:
        raise ValueError(
            f"{field} cannot contain more than {maximum} items."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in value
    ):
        raise ValueError(
            f"Every item in {field} must be non-empty text."
        )

    return True


# --------------------------------------------------
# PROMPT GENERATION
# --------------------------------------------------

def build_learning_prompt(
    employee,
    skill_name,
    objective,
    decision
):
    """
    Generate a structured learning activity with
    atomic V6 assessment rubric criteria.
    """

    return f"""
Create a structured learning activity for an employee.

EMPLOYEE
- Job role: {employee['job_role']}
- Experience level: {employee['experience_level']}

SKILL
- Name: {skill_name}

LEARNING OBJECTIVE
- Objective: {objective['objective_name']}
- Description: {objective['description']}
- Difficulty: {objective['difficulty_level']}

ADAPTIVE DECISION
- Action code: {decision['action_code']}
- Recommended action: {decision['action']}

TEACHING REQUIREMENTS
- Create a technically accurate lesson focused on this objective.
- Adapt explanations to the employee's experience level.
- For beginners, use simple language and step-by-step examples.
- For intermediate learners, explain underlying concepts and
  practical applications.
- Include 3 to 6 key concepts.
- Include at least 2 distinct worked examples.
- Create exactly 3 structured practice questions.
- Include exactly 3 concise recap points.

PRACTICE QUESTION FIELDS

Each practice question must contain exactly:
- question
- expected_answer
- essential_concepts
- optional_concepts
- common_misconceptions

V6 RUBRIC FORMAT

Each criterion must contain:
- concept: A concise description of one independently
  assessable learning outcome.
- required_evidence: A list of specific, observable
  evidence requirements.
- excludes: A list of insufficient or incorrect answer
  patterns that must not be mistaken for satisfying
  this criterion.

Do not include marks. Python assigns marks after generation.

CRITICAL CRITERION DESIGN RULES

1. Every criterion must evaluate ONE independently
   assessable concept, skill, or learning outcome.

2. Prefer ONE primary required_evidence item per criterion.

3. Split different concepts into separate criteria,
   even when they appear in the same practice question.

4. Never combine a definition and a comparison into
   one criterion.

5. Never combine unrelated facts, explanations,
   procedures, or skills into one criterion.

6. A comparison is one independently assessable concept.
   Its evidence requirement must explicitly identify
   both sides and the relationship between them.

7. For example, explaining how ML differs from traditional
   programming must require both:
   - ML learns patterns from data.
   - Traditional programming uses explicitly
     developer-written rules.

8. Evidence that demonstrates only one side of a comparison
   must not satisfy the comparison criterion.

9. Do not treat a related statement, keyword, or general
   explanation as proof of a more specific requirement.

10. Every evidence requirement must describe something
    that can actually be observed in an employee answer.

11. Keep evidence requirements specific, concise,
    technically accurate, and independently assessable.

12. Avoid vague requirements such as:
    "Shows understanding"
    "Explains the concept properly"
    "Demonstrates good knowledge"

13. Do not require exact wording or specific keywords.

14. Accept technically correct equivalent explanations.

15. Do not infer knowledge that the employee has
    not explicitly communicated.

16. Essential criteria must directly answer the
    practice question.

17. Optional criteria must assess genuinely additional
    knowledge beyond the essential answer.

18. Do not repeat the same evidence requirement across
    multiple criteria.

19. Each criterion must be independently scoreable.

20. A criterion with multiple required evidence items
    is satisfied only when ALL its requirements
    are demonstrated.

21. Use no more than 3 essential criteria.

22. Use no more than 2 optional criteria.

23. Omit optional criteria when no meaningful
    additional knowledge exists.

24. Exclusions must be specific to their own criterion.

25. Missing evidence for one criterion must not
    automatically imply an unrelated misconception.

26. Expected answers must explicitly cover every
    essential criterion.

IMPORTANT RUBRIC DESIGN EXAMPLE

Question:
"Define Machine Learning in your own words and explain
how it differs from traditional software development."

CORRECT DESIGN:

Essential criterion 1:

{{
  "concept": "Explains that machine learning learns from data.",
  "required_evidence": [
    "States that machine learning learns patterns or relationships from data or experience."
  ],
  "excludes": [
    "Only defines artificial intelligence without explaining learning from data."
  ]
}}

Essential criterion 2:

{{
  "concept": "Distinguishes machine learning from traditional programming.",
  "required_evidence": [
    "Contrasts ML learning patterns from data with traditional programming using rules explicitly written by developers."
  ],
  "excludes": [
    "Only describes machine learning without comparing it with traditional programming.",
    "Claims that both approaches require developers to manually write all the rules."
  ]
}}

These are TWO separate criteria because they assess
different learning outcomes.

Do NOT combine them into one criterion.

Another example:

Question:
"What happens when an integer and a string are added directly?"

Suitable essential criterion 1:

{{
  "concept": "Identifies the resulting error.",
  "required_evidence": [
    "States that the operation raises a TypeError."
  ],
  "excludes": [
    "Only states that the operation fails without identifying the error."
  ]
}}

Suitable essential criterion 2:

{{
  "concept": "Identifies the incompatible operand types.",
  "required_evidence": [
    "Identifies that the operation combines an integer with a string."
  ],
  "excludes": [
    "Only states that the operands are incompatible without identifying their types."
  ]
}}

Suitable optional criterion:

{{
  "concept": "Explains how explicit conversion resolves the error.",
  "required_evidence": [
    "Identifies explicit type conversion as a solution.",
    "Provides an appropriate conversion example such as int(y)."
  ],
  "excludes": [
    "Only identifies the TypeError.",
    "Only explains why the operand types are incompatible."
  ]
}}

The optional criterion must NOT be awarded merely
because the employee explains why the operation fails.

MARKING POLICY

- Do not generate marks or scores.
- Python assigns 80 essential and 20 optional marks
  when optional criteria exist.
- If no optional criteria exist, essential criteria
  receive 100 marks.
- Every criterion receives full or zero marks.
- Python calculates all criterion marks.
- Do not include marks in generated JSON.

CONTENT QUALITY

- Expected answers must cover all essential criteria.
- Use technically accurate explanations.
- Avoid unnecessary advanced concepts.
- Adapt complexity to the employee's experience level.
- Do not assume previous objectives are completed.
- Do not claim that the employee has mastered a topic.
- Do not invent company policies.
- Worked examples must be distinct.
- Common misconceptions must be relevant.
- Do not include duplicate JSON keys.

OUTPUT RULES

- Return exactly one valid JSON object.
- Do not use Markdown fences or introductory text.
- Do not include marks.
- Follow the exact structure below.

STRUCTURE:

{{
  "title": "Lesson title",
  "lesson": "Detailed lesson explanation",
  "key_concepts": [
    "Concept 1",
    "Concept 2",
    "Concept 3"
  ],
  "worked_examples": [
    "First worked example",
    "Second worked example"
  ],
  "practice_questions": [
    {{
      "question": "Practice question 1",
      "expected_answer": "Complete expected answer",
      "essential_concepts": [
        {{
          "concept": "Essential criterion",
          "required_evidence": [
            "Observable evidence requirement"
          ],
          "excludes": [
            "Insufficient evidence example"
          ]
        }}
      ],
      "optional_concepts": [],
      "common_misconceptions": [
        "Relevant misconception"
      ]
    }},
    {{
      "question": "Practice question 2",
      "expected_answer": "Complete expected answer",
      "essential_concepts": [
        {{
          "concept": "Essential criterion",
          "required_evidence": [
            "Observable evidence requirement"
          ],
          "excludes": []
        }}
      ],
      "optional_concepts": [],
      "common_misconceptions": []
    }},
    {{
      "question": "Practice question 3",
      "expected_answer": "Complete expected answer",
      "essential_concepts": [
        {{
          "concept": "Essential criterion",
          "required_evidence": [
            "Observable evidence requirement"
          ],
          "excludes": []
        }}
      ],
      "optional_concepts": [],
      "common_misconceptions": []
    }}
  ],
  "recap": [
    "Recap point 1",
    "Recap point 2",
    "Recap point 3"
  ]
}}
"""
# --------------------------------------------------
# PRACTICE QUESTION VALIDATION
# --------------------------------------------------

def validate_raw_criterion(
    criterion,
    question_number,
    category,
    index,
    allow_marks=True
):
    """Validate and normalize checks for one rubric criterion."""

    label = f"Question {question_number}: {category} criterion {index}"

    if not isinstance(criterion, dict):
        raise ValueError(f"{label} must be an object.")

    required_fields = {
        "concept",
        "required_evidence",
        "excludes"
    }

    if allow_marks:
        required_fields.add("marks")

    if set(criterion.keys()) != required_fields:
        raise ValueError(
            f"{label} must contain exactly "
            f"{sorted(required_fields)}."
        )

    concept = criterion["concept"]
    if not isinstance(concept, str) or not concept.strip():
        raise ValueError(f"{label} concept must be non-empty text.")

    required_evidence = criterion["required_evidence"]
    if not isinstance(required_evidence, list) or not required_evidence:
        raise ValueError(
            f"{label} required_evidence must be a non-empty list."
        )

    if len(required_evidence) > MAX_EVIDENCE_REQUIREMENTS:
        raise ValueError(
            f"{label} cannot contain more than "
            f"{MAX_EVIDENCE_REQUIREMENTS} evidence requirements."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in required_evidence
    ):
        raise ValueError(
            f"{label} evidence requirements must be non-empty text."
        )

    excludes = criterion["excludes"]
    if not isinstance(excludes, list):
        raise ValueError(f"{label} excludes must be a list.")

    if len(excludes) > MAX_EXCLUSIONS:
        raise ValueError(
            f"{label} cannot contain more than "
            f"{MAX_EXCLUSIONS} exclusions."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in excludes
    ):
        raise ValueError(
            f"{label} exclusions must be non-empty text."
        )

    if allow_marks:
        marks = criterion["marks"]
        if (
            isinstance(marks, bool)
            or not isinstance(marks, int)
            or marks < 1
        ):
            raise ValueError(f"{label} marks must be a positive integer.")


def validate_practice_question(
    question,
    question_number,
    allow_marks=True
):
    """Validate one structured practice question."""

    if not isinstance(question, dict):
        raise ValueError(
            f"Question {question_number} must be an object."
        )

    required_fields = {
        "question",
        "expected_answer",
        "essential_concepts",
        "optional_concepts",
        "common_misconceptions"
    }

    if set(question.keys()) != required_fields:
        raise ValueError(
            f"Question {question_number} must contain exactly "
            "the required fields."
        )

    for field in ("question", "expected_answer"):
        if (
            not isinstance(question[field], str)
            or not question[field].strip()
        ):
            raise ValueError(
                f"Question {question_number}: "
                f"{field} must be non-empty text."
            )

    essential = question["essential_concepts"]
    optional = question["optional_concepts"]
    misconceptions = question["common_misconceptions"]

    if not isinstance(essential, list) or not essential:
        raise ValueError(
            f"Question {question_number} needs essential criteria."
        )

    if not isinstance(optional, list):
        raise ValueError(
            f"Question {question_number}: "
            "optional_concepts must be a list."
        )

    if len(essential) > MAX_ESSENTIAL_CRITERIA:
        raise ValueError(
            f"Question {question_number}: "
            "too many essential criteria."
        )

    if len(optional) > MAX_OPTIONAL_CRITERIA:
        raise ValueError(
            f"Question {question_number}: "
            "too many optional criteria."
        )

    if not isinstance(misconceptions, list):
        raise ValueError(
            f"Question {question_number}: "
            "common_misconceptions must be a list."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in misconceptions
    ):
        raise ValueError(
            f"Question {question_number}: misconceptions "
            "must contain non-empty strings."
        )

    seen_concepts = set()
    seen_evidence = set()

    for category, criteria in (
        ("essential", essential),
        ("optional", optional)
    ):
        for index, criterion in enumerate(criteria, start=1):

            validate_raw_criterion(
                criterion,
                question_number,
                category,
                index,
                allow_marks=allow_marks
            )

            normalized_concept = normalize_text(
                criterion["concept"]
            )

            if normalized_concept in seen_concepts:
                raise ValueError(
                    f"Question {question_number}: duplicate "
                    f"criterion concept: {criterion['concept']}"
                )

            seen_concepts.add(normalized_concept)

            for evidence in criterion["required_evidence"]:
                normalized = normalize_text(evidence)

                if normalized in seen_evidence:
                    raise ValueError(
                        f"Question {question_number}: duplicated "
                        f"evidence requirement: {evidence}"
                    )

                seen_evidence.add(normalized)

    if allow_marks:
        total_marks = sum(
            item["marks"]
            for item in essential + optional
        )

        if total_marks != EXPECTED_RUBRIC_TOTAL:
            raise ValueError(
                f"Question {question_number}: rubric totals "
                f"{total_marks}, not {EXPECTED_RUBRIC_TOTAL}."
            )

    return True


# --------------------------------------------------
# COMPLETE ACTIVITY VALIDATION
# --------------------------------------------------

def validate_learning_activity(activity):
    """Validate a complete normalized V6 activity."""

    if not isinstance(activity, dict):
        raise ValueError(
            "The generated learning activity must be a JSON object."
        )

    required_fields = {
        "title",
        "lesson",
        "key_concepts",
        "worked_examples",
        "practice_questions",
        "recap"
    }

    if set(activity.keys()) != required_fields:
        raise ValueError(
            "The activity must contain exactly the required fields."
        )

    for field in ("title", "lesson"):
        if (
            not isinstance(activity[field], str)
            or not activity[field].strip()
        ):
            raise ValueError(
                f"{field} must be non-empty text."
            )

    validate_string_list(activity, "key_concepts", 3, 6)
    validate_string_list(activity, "worked_examples", 2)
    validate_string_list(activity, "recap", 3, 5)

    questions = activity["practice_questions"]

    if not isinstance(questions, list):
        raise ValueError(
            "practice_questions must be a list."
        )

    if len(questions) != EXPECTED_PRACTICE_QUESTION_COUNT:
        raise ValueError(
            f"Exactly {EXPECTED_PRACTICE_QUESTION_COUNT} "
            "practice questions are required."
        )

    for index, question in enumerate(questions, start=1):
        validate_practice_question(
            question,
            index,
            allow_marks=True
        )

    return True


# --------------------------------------------------
# DETERMINISTIC MARK ALLOCATION
# --------------------------------------------------

def distribute_marks(total_marks, criterion_count):
    """
    Distribute integer marks evenly across criteria.

    Remainder marks are assigned in order.

    Both arguments must be positive integers, and
    every criterion must receive at least one mark.
    """

    if (
        isinstance(total_marks, bool)
        or not isinstance(total_marks, int)
    ):
        raise ValueError(
            "Total marks must be an integer."
        )

    if (
        isinstance(criterion_count, bool)
        or not isinstance(criterion_count, int)
    ):
        raise ValueError(
            "Criterion count must be an integer."
        )

    if total_marks <= 0:
        raise ValueError(
            "Total marks must be greater than zero."
        )

    if criterion_count <= 0:
        raise ValueError(
            "At least one criterion is required."
        )

    if total_marks < criterion_count:
        raise ValueError(
            "Available marks cannot give every criterion "
            "at least one mark."
        )

    base_marks, remainder = divmod(
        total_marks,
        criterion_count
    )

    return [
        base_marks + (1 if index < remainder else 0)
        for index in range(criterion_count)
    ]

def apply_deterministic_rubric_marks(activity):
    """
    Validate raw criteria and assign marks in Python.

    Optional criteria exist:
        80 essential + 20 optional.

    No optional criteria:
        100 essential.
    """

    if not isinstance(activity, dict):
        raise ValueError(
            "Activity must be an object."
        )

    questions = activity.get("practice_questions")

    if not isinstance(questions, list):
        raise ValueError(
            "practice_questions must be a list."
        )

    if len(questions) != EXPECTED_PRACTICE_QUESTION_COUNT:
        raise ValueError(
            "Exactly 3 practice questions are required."
        )

    for question_number, question in enumerate(questions, start=1):

        if not isinstance(question, dict):
            raise ValueError(
                f"Question {question_number} must be an object."
            )

        required_fields = {
            "question",
            "expected_answer",
            "essential_concepts",
            "optional_concepts",
            "common_misconceptions"
        }

        if set(question.keys()) != required_fields:
            raise ValueError(
                f"Question {question_number} has invalid fields."
            )

        essential = question["essential_concepts"]
        optional = question["optional_concepts"]

        if not isinstance(essential, list) or not essential:
            raise ValueError(
                f"Question {question_number} needs essential criteria."
            )

        if not isinstance(optional, list):
            raise ValueError(
                f"Question {question_number}: optional_concepts "
                "must be a list."
            )

        if len(essential) > MAX_ESSENTIAL_CRITERIA:
            raise ValueError(
                f"Question {question_number}: too many essential criteria."
            )

        if len(optional) > MAX_OPTIONAL_CRITERIA:
            raise ValueError(
                f"Question {question_number}: too many optional criteria."
            )

        # Validate raw criteria before assigning marks.
        validate_practice_question(
            question,
            question_number,
            allow_marks=False
        )

        essential_total = (
            ESSENTIAL_MARKS_WITH_OPTIONAL
            if optional
            else EXPECTED_RUBRIC_TOTAL
        )

        optional_total = (
            OPTIONAL_MARKS_WITH_OPTIONAL
            if optional
            else 0
        )

        essential_marks = distribute_marks(
            essential_total,
            len(essential)
        )

        optional_marks = (
            distribute_marks(optional_total, len(optional))
            if optional
            else []
        )

        question["essential_concepts"] = [
            {
                "concept": criterion["concept"].strip(),
                "required_evidence": [
                    item.strip()
                    for item in criterion["required_evidence"]
                ],
                "excludes": [
                    item.strip()
                    for item in criterion["excludes"]
                ],
                "marks": marks
            }
            for criterion, marks in zip(
                essential,
                essential_marks
            )
        ]

        question["optional_concepts"] = [
            {
                "concept": criterion["concept"].strip(),
                "required_evidence": [
                    item.strip()
                    for item in criterion["required_evidence"]
                ],
                "excludes": [
                    item.strip()
                    for item in criterion["excludes"]
                ],
                "marks": marks
            }
            for criterion, marks in zip(
                optional,
                optional_marks
            )
        ]

    return activity


# --------------------------------------------------
# DUPLICATE JSON KEY DETECTION
# --------------------------------------------------

def reject_duplicate_json_keys(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(
                f"Duplicate JSON property detected: {key}"
            )

        result[key] = value

    return result


# --------------------------------------------------
# JSON RESPONSE PARSING
# --------------------------------------------------

def parse_learning_response(response_text):
    if (
        not isinstance(response_text, str)
        or not response_text.strip()
    ):
        raise ValueError(
            "The AI returned an empty response."
        )

    cleaned = response_text.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        if lines and lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]

        cleaned = "\n".join(lines).strip()

    try:
        activity = json.loads(
            cleaned,
            object_pairs_hook=reject_duplicate_json_keys
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Malformed or incomplete JSON: {error}"
        ) from error

    activity = apply_deterministic_rubric_marks(activity)

    validate_learning_activity(activity)

    return activity


# --------------------------------------------------
# OPENROUTER RESPONSE VALIDATION
# --------------------------------------------------

def extract_response_content(response):
    choices = getattr(response, "choices", None)

    if not choices:
        raise ValueError(
            "OpenRouter returned no completion choices."
        )

    choice = choices[0]

    if getattr(choice, "finish_reason", None) == "length":
        raise ValueError(
            "The model reached its token limit before completing "
            "the activity."
        )

    message = getattr(choice, "message", None)

    if message is None:
        raise ValueError(
            "OpenRouter returned an empty assistant message."
        )

    refusal = getattr(message, "refusal", None)

    if refusal:
        raise ValueError(
            f"The model refused the request: {refusal}"
        )

    content = getattr(message, "content", None)

    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            "The model returned no usable content."
        )

    return content


# --------------------------------------------------
# OPENROUTER API CALL
# --------------------------------------------------

def request_model_response(client, messages, max_tokens):
    return client.chat.send(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=max_tokens,
        reasoning={"enabled": False},
        stream=False
    )


# --------------------------------------------------
# GENERATE AND VALIDATE ACTIVITY
# --------------------------------------------------

def generate_activity_with_client(
    client,
    employee,
    skill_name,
    objective,
    decision
):
    prompt = build_learning_prompt(
        employee=employee,
        skill_name=skill_name,
        objective=objective,
        decision=decision
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are an experienced technical instructor and "
                "assessment designer. Generate accurate lessons and "
                "atomic, non-overlapping rubric criteria. Every "
                "criterion must include required_evidence and excludes. "
                "Do not generate marks. Return one valid JSON object."
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    print("\nGenerating learning activity...")

    response = request_model_response(
        client=client,
        messages=messages,
        max_tokens=MAX_COMPLETION_TOKENS
    )

    activity = parse_learning_response(
        extract_response_content(response)
    )

    print(
        "V6 activity generated, rubric marks assigned, "
        "and validation passed."
    )

    return activity


# --------------------------------------------------
# GENERATE ACTIVITY FOR ONE SKILL
# --------------------------------------------------

def generate_skill_learning_activity(
    client,
    employee,
    skill_path
):
    adaptive_path = generate_skill_adaptive_decisions(skill_path)
    next_action = adaptive_path["next_action"]

    if next_action["objective_id"] is None:
        return {
            "skill_id": skill_path["skill_id"],
            "skill_name": skill_path["skill_name"],
            "status": "No Available Objective",
            "activity": None,
            "message": next_action["reason"]
        }

    action_code = next_action["action_code"]

    if action_code not in SUPPORTED_ACTIONS:
        return {
            "skill_id": skill_path["skill_id"],
            "skill_name": skill_path["skill_name"],
            "status": "Activity Not Generated",
            "objective_id": next_action["objective_id"],
            "objective_name": next_action["objective_name"],
            "action_code": action_code,
            "activity": None,
            "message": (
                "The recommended action requires an assessment "
                "or prerequisite workflow rather than a new lesson."
            )
        }

    objective = next(
        (
            item for item in skill_path["objectives"]
            if item["objective_id"] == next_action["objective_id"]
        ),
        None
    )

    if objective is None:
        raise ValueError(
            "The recommended objective could not be found."
        )

    activity = generate_activity_with_client(
        client=client,
        employee=employee,
        skill_name=skill_path["skill_name"],
        objective=objective,
        decision=next_action
    )

    return {
        "skill_id": skill_path["skill_id"],
        "skill_name": skill_path["skill_name"],
        "objective_id": objective["objective_id"],
        "objective_name": objective["objective_name"],
        "learning_status": objective["status"],
        "action_code": action_code,
        "recommended_action": next_action["action"],
        "status": "Generated",
        "activity": activity,
        "message": "V6 learning activity generated and validated."
    }


# --------------------------------------------------
# SAVE GENERATED ACTIVITY
# --------------------------------------------------

def persist_generated_activity(employee_id, result):
    if result["status"] != "Generated":
        return result

    validate_learning_activity(result["activity"])

    saved_activity = save_learning_activity(
        employee_id=employee_id,
        skill_id=result["skill_id"],
        objective_id=result["objective_id"],
        action_code=result["action_code"],
        activity=result["activity"]
    )

    result["activity_id"] = saved_activity["activity_id"]
    result["created_at"] = saved_activity["created_at"]
    result["persistence_status"] = "Saved"

    result["message"] = (
        "Learning activity generated, validated and saved successfully."
    )

    return result


# --------------------------------------------------
# GENERATE AND SAVE EMPLOYEE ACTIVITIES
# --------------------------------------------------

def generate_employee_learning_activities(employee_id):
    initialize_learning_activity_tables()

    learning_report = generate_learning_path(employee_id)
    api_key = get_api_key()

    generated_activities = []

    with OpenRouter(api_key=api_key) as client:

        for skill_path in learning_report["learning_paths"]:

            result = generate_skill_learning_activity(
                client=client,
                employee=learning_report["employee"],
                skill_path=skill_path
            )

            result = persist_generated_activity(
                employee_id=employee_id,
                result=result
            )

            generated_activities.append(result)

    return {
        "employee": learning_report["employee"],
        "learning_goals": learning_report["learning_goals"],
        "total_activities": sum(
            1 for item in generated_activities
            if item["status"] == "Generated"
        ),
        "saved_activities": sum(
            1 for item in generated_activities
            if item.get("persistence_status") == "Saved"
        ),
        "learning_activities": generated_activities
    }


# --------------------------------------------------
# RETRIEVAL FUNCTIONS
# --------------------------------------------------

def retrieve_saved_activity(activity_id, employee_id):
    return get_learning_activity(
        activity_id=activity_id,
        employee_id=employee_id
    )


def retrieve_latest_activity(employee_id, objective_id):
    return get_latest_learning_activity(
        employee_id=employee_id,
        objective_id=objective_id
    )


def retrieve_employee_activity_history(employee_id):
    return get_employee_learning_activities(
        employee_id=employee_id
    )


# --------------------------------------------------
# DISPLAY LEARNING ACTIVITIES
# --------------------------------------------------

def display_learning_activities(report):
    print("\n" + "=" * 75)
    print("WORKMATE AI - AI LEARNING ACTIVITY GENERATOR")
    print("=" * 75)

    employee = report["employee"]

    print(f"\nEmployee: {employee['name']}")
    print(f"Job Role: {employee['job_role']}")
    print(f"Experience: {employee['experience_level']}")

    print(f"\nGenerated Activities: {report['total_activities']}")
    print(f"Saved Activities: {report['saved_activities']}")

    for item in report["learning_activities"]:

        print("\n" + "-" * 75)
        print(f"SKILL: {item['skill_name']}")
        print("-" * 75)

        print(f"Status: {item['status']}")

        if item["status"] != "Generated":
            print(f"Message: {item['message']}")
            continue

        print(f"Objective: {item['objective_name']}")
        print(f"Learning Status: {item['learning_status']}")
        print(f"Action: {item['recommended_action']}")
        print(f"Activity ID: {item['activity_id']}")
        print(f"Saved At: {item['created_at']}")

        activity = item["activity"]

        print("\n" + "=" * 65)
        print(activity["title"])
        print("=" * 65)

        print("\nLESSON")
        print("-" * 65)
        print(activity["lesson"])

        print("\nKEY CONCEPTS")
        print("-" * 65)

        for index, concept in enumerate(
            activity["key_concepts"],
            start=1
        ):
            print(f"{index}. {concept}")

        print("\nWORKED EXAMPLES")
        print("-" * 65)

        for index, example in enumerate(
            activity["worked_examples"],
            start=1
        ):
            print(f"\nExample {index}:")
            print(example)

        print("\nPRACTICE QUESTIONS AND V6 RUBRICS")
        print("-" * 65)

        for index, question_data in enumerate(
            activity["practice_questions"],
            start=1
        ):
            print(f"\nQuestion {index}:")
            print(question_data["question"])

            print("\nExpected answer:")
            print(question_data["expected_answer"])

            for field, label in (
                ("essential_concepts", "Essential criteria"),
                ("optional_concepts", "Optional criteria")
            ):
                print(f"\n{label}:")

                criteria = question_data[field]

                if not criteria:
                    print("- None")
                    continue

                for criterion in criteria:
                    print(
                        f"\n- {criterion['concept']} "
                        f"({criterion['marks']} marks)"
                    )

                    print("  Required evidence:")
                    for evidence in criterion["required_evidence"]:
                        print(f"    - {evidence}")

                    print("  Excludes:")
                    if criterion["excludes"]:
                        for exclusion in criterion["excludes"]:
                            print(f"    - {exclusion}")
                    else:
                        print("    - None")

            print("\nCommon misconceptions:")
            for misconception in question_data["common_misconceptions"]:
                print(f"- {misconception}")

        print("\nRECAP")
        print("-" * 65)

        for point in activity["recap"]:
            print(f"- {point}")

    print("\n" + "=" * 75)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    try:
        report = generate_employee_learning_activities(
            employee_id=1
        )

        display_learning_activities(report)

    except Exception as error:
        print("\nLearning activity generation failed:")
        print(error)
