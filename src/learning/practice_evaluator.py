import json
import copy
import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openrouter import OpenRouter
from openrouter.errors import OpenRouterError, NoResponseError


# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from database.database import get_connection


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "nvidia/nemotron-3.5-lightning:free"

MAX_COMPLETION_TOKENS = 1800
MAX_CRITERION_RETRIES = 1

MIN_SCORE = 0
MAX_SCORE = 100

EXPECTED_RUBRIC_TOTAL = 100

EVALUATION_VERSION = "V6 Evidence Requirement Evaluator"


class AIResponseValidationError(ValueError):
    pass


class AIRefusalError(RuntimeError):
    pass


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

def get_api_key():
    load_dotenv(dotenv_path=BASE_DIR / ".env")

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY was not found. "
            "Check your .env file."
        )

    return api_key


# --------------------------------------------------
# GENERAL VALIDATION
# --------------------------------------------------

def validate_positive_integer(value, field_name):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(
            f"{field_name} must be a positive integer."
        )


def normalize_text(value):
    return " ".join(value.casefold().split())


def reject_duplicate_json_keys(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(
                f"Duplicate JSON property: {key}"
            )

        result[key] = value

    return result


def parse_json_response(response_text):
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
        return json.loads(
            cleaned,
            object_pairs_hook=reject_duplicate_json_keys
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON returned by AI: {error}"
        ) from error


# --------------------------------------------------
# EXACT QUOTATION VALIDATION
# --------------------------------------------------

def validate_exact_quote(
    employee_answer,
    evidence_quote,
    positive_result,
    label
):
    """
    Validate that a model-provided quotation is an exact
    substring of the employee's submitted answer.

    This validates quotation presence, not semantic correctness.
    """

    if not isinstance(employee_answer, str):
        raise ValueError(
            "Employee answer must be a string."
        )

    if not isinstance(evidence_quote, str):
        raise ValueError(
            f"{label}: quotation must be a string."
        )

    if not isinstance(positive_result, bool):
        raise ValueError(
            f"{label}: result must be a boolean."
        )

    if not positive_result:
        if evidence_quote != "":
            raise ValueError(
                f"{label}: a negative result must have "
                "an empty evidence quotation."
            )

        return True

    if not evidence_quote.strip():
        raise ValueError(
            f"{label}: a positive result requires a quotation."
        )

    if evidence_quote not in employee_answer:
        raise ValueError(
            f"{label}: quotation does not appear exactly "
            "in the employee's submitted answer."
        )

    return True


# --------------------------------------------------
# RETRIEVE AND VALIDATE STORED ACTIVITY RUBRIC
# --------------------------------------------------

def get_stored_practice_rubric(attempt):
    try:
        activity = json.loads(
            attempt["activity_content"]
        )

    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError(
            f"Invalid stored activity content: {error}"
        ) from error

    if not isinstance(activity, dict):
        raise ValueError(
            "Activity content must be a JSON object."
        )

    questions = activity.get("practice_questions")

    if not isinstance(questions, list):
        raise ValueError(
            "Activity has no valid practice questions."
        )

    question_index = attempt["question_index"]

    if (
        isinstance(question_index, bool)
        or not isinstance(question_index, int)
        or question_index <= 0
        or question_index > len(questions)
    ):
        raise ValueError(
            "Practice question index does not exist."
        )

    question = questions[question_index - 1]

    # --------------------------------------------------
    # LEGACY TEXT QUESTION
    # --------------------------------------------------

    if isinstance(question, str):
        if question.strip() != attempt["question_text"].strip():
            raise ValueError(
                "Stored question does not match submitted question."
            )

        return None

    if not isinstance(question, dict):
        raise ValueError(
            "Invalid structured practice question."
        )

    question_text = question.get("question")
    expected_answer = question.get("expected_answer")

    if (
        not isinstance(question_text, str)
        or not question_text.strip()
    ):
        raise ValueError(
            "Structured question text is invalid."
        )

    if question_text.strip() != attempt["question_text"].strip():
        raise ValueError(
            "Stored question does not match submitted question."
        )

    if (
        not isinstance(expected_answer, str)
        or not expected_answer.strip()
    ):
        raise ValueError(
            "Expected answer is missing."
        )

    essential = question.get("essential_concepts")
    optional = question.get("optional_concepts")
    misconceptions = question.get("common_misconceptions")

    if not isinstance(essential, list) or not essential:
        raise ValueError(
            "At least one essential rubric criterion is required."
        )

    if not isinstance(optional, list):
        raise ValueError(
            "Optional concepts must be a list."
        )

    if not isinstance(misconceptions, list):
        raise ValueError(
            "Common misconceptions must be a list."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in misconceptions
    ):
        raise ValueError(
            "Misconceptions must contain non-empty strings."
        )

    criteria = []
    seen_concepts = set()
    seen_evidence = set()
    total_marks = 0

    for category, concepts in (
        ("essential", essential),
        ("optional", optional)
    ):
        for index, item in enumerate(concepts, start=1):

            if not isinstance(item, dict):
                raise ValueError(
                    "Rubric criteria must be objects."
                )

            concept = item.get("concept")
            marks = item.get("marks")

            if (
                not isinstance(concept, str)
                or not concept.strip()
            ):
                raise ValueError(
                    "Rubric concept cannot be empty."
                )

            if (
                isinstance(marks, bool)
                or not isinstance(marks, int)
                or marks <= 0
                or marks > EXPECTED_RUBRIC_TOTAL
            ):
                raise ValueError(
                    "Rubric marks must be positive integers."
                )

            normalized_concept = normalize_text(concept)

            if normalized_concept in seen_concepts:
                raise ValueError(
                    f"Duplicate rubric concept: {concept}"
                )

            seen_concepts.add(normalized_concept)

            # --------------------------------------------------
            # V6 CRITERION
            # --------------------------------------------------

            has_evidence = "required_evidence" in item
            has_exclusions = "excludes" in item

            if has_evidence != has_exclusions:
                raise ValueError(
                    f"Criterion {concept} must contain both "
                    "required_evidence and excludes."
                )

            if has_evidence:
                if set(item.keys()) != {
                    "concept",
                    "required_evidence",
                    "excludes",
                    "marks"
                }:
                    raise ValueError(
                        f"V6 criterion {concept} has invalid fields."
                    )

                required_evidence = item["required_evidence"]
                excludes = item["excludes"]

                if (
                    not isinstance(required_evidence, list)
                    or not required_evidence
                ):
                    raise ValueError(
                        f"Criterion {concept} needs "
                        "required evidence."
                    )

                if not all(
                    isinstance(value, str) and value.strip()
                    for value in required_evidence
                ):
                    raise ValueError(
                        f"Criterion {concept} has invalid "
                        "evidence requirements."
                    )

                if not isinstance(excludes, list):
                    raise ValueError(
                        f"Criterion {concept}: excludes "
                        "must be a list."
                    )

                if not all(
                    isinstance(value, str) and value.strip()
                    for value in excludes
                ):
                    raise ValueError(
                        f"Criterion {concept} has invalid exclusions."
                    )

                for evidence in required_evidence:
                    normalized = normalize_text(evidence)

                    if normalized in seen_evidence:
                        raise ValueError(
                            "Duplicate evidence requirement "
                            f"found: {evidence}"
                        )

                    seen_evidence.add(normalized)

                if len(required_evidence) > 3:
                    raise ValueError(
                        f"Criterion {concept} has too many "
                        "evidence requirements."
                    )

                if len(excludes) > 4:
                    raise ValueError(
                        f"Criterion {concept} has too many exclusions."
                    )

                if len({
                    normalize_text(value)
                    for value in required_evidence
                }) != len(required_evidence):
                    raise ValueError(
                        f"Criterion {concept} has duplicate "
                        "evidence requirements."
                    )

                if len({
                    normalize_text(value)
                    for value in excludes
                }) != len(excludes):
                    raise ValueError(
                        f"Criterion {concept} has duplicate exclusions."
                    )

                criterion_version = "V6"

            # --------------------------------------------------
            # LEGACY STRUCTURED CRITERION
            # --------------------------------------------------

            else:
                if set(item.keys()) != {"concept", "marks"}:
                    raise ValueError(
                        f"Legacy criterion {concept} has invalid fields."
                    )

                required_evidence = []
                excludes = []
                criterion_version = "Legacy"

            criteria.append({
                "criterion_id": f"{category}_{index}",
                "category": category,
                                "concept": concept.strip(),
                "maximum_marks": marks,
                "criterion_version": criterion_version,
                "required_evidence": required_evidence,
                "excludes": excludes
            })

            total_marks += marks

    if total_marks != EXPECTED_RUBRIC_TOTAL:
        raise ValueError(
            f"Rubric totals {total_marks}; "
            f"expected {EXPECTED_RUBRIC_TOTAL}."
        )

    return {
        "question": question_text,
        "expected_answer": expected_answer,
        "criteria": criteria,
        "common_misconceptions": misconceptions
    }


# --------------------------------------------------
# RETRIEVE PENDING ATTEMPT
# --------------------------------------------------

def get_pending_attempt(attempt_id, employee_id):
    validate_positive_integer(attempt_id, "Attempt ID")
    validate_positive_integer(employee_id, "Employee ID")

    validate_positive_integer(employee_id, "Employee ID")

    connection = get_connection()

    try:
        row = connection.execute(
            """
            SELECT
                p.attempt_id,
                p.activity_id,
                p.employee_id,
                p.question_index,
                p.question_text,
                p.employee_answer,
                p.evaluation_status,

                l.title AS activity_title,
                l.activity_content,

                s.skill_name,

                o.objective_name,
                o.description AS objective_description,
                o.difficulty_level

            FROM practice_attempts p

            JOIN learning_activities l
                ON p.activity_id = l.activity_id

            JOIN skills s
                ON l.skill_id = s.skill_id

            JOIN learning_objectives o
                ON l.objective_id = o.objective_id

            WHERE p.attempt_id = ?
            AND p.employee_id = ?
            """,
            (attempt_id, employee_id)
        ).fetchone()

        if row is None:
            raise ValueError(
                "Practice attempt was not found for this employee."
            )

        attempt = dict(row)

        if attempt["evaluation_status"] != "Pending":
            raise ValueError(
                "This practice attempt has already been evaluated."
            )

        if (
            not isinstance(attempt["employee_answer"], str)
            or not attempt["employee_answer"].strip()
        ):
            raise ValueError(
                "The employee answer is empty."
            )

        attempt["rubric"] = get_stored_practice_rubric(attempt)

        return attempt

    finally:
        connection.close()


# --------------------------------------------------
# FIND NEXT PENDING ATTEMPT
# --------------------------------------------------

def get_next_pending_attempt_id(employee_id):
    validate_positive_integer(employee_id, "Employee ID")

    connection = get_connection()

    try:
        row = connection.execute(
            """
            SELECT attempt_id

            FROM practice_attempts

            WHERE employee_id = ?
            AND evaluation_status = 'Pending'

            ORDER BY attempted_at ASC, attempt_id ASC

            LIMIT 1
            """,
            (employee_id,)
        ).fetchone()

        if row is None:
            return None

        return row["attempt_id"]

    finally:
        connection.close()


# --------------------------------------------------
# OPENROUTER RESPONSE EXTRACTION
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
            "The model reached its token limit."
        )

    message = getattr(choice, "message", None)

    if message is None:
        raise ValueError(
            "OpenRouter returned no assistant message."
        )

    refusal = getattr(message, "refusal", None)

    if refusal:
        raise AIRefusalError(
            f"The model refused the evaluation: {refusal}"
        )

    content = getattr(message, "content", None)

    if (
        not isinstance(content, str)
        or not content.strip()
    ):
        raise AIResponseValidationError(
            "The model returned empty evaluation content."
        )

    return content


# --------------------------------------------------
# OPENROUTER API CALL
# --------------------------------------------------

def request_ai_json(client, prompt, system_instruction):
    response = client.chat.send(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_instruction
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=MAX_COMPLETION_TOKENS,
        reasoning={"enabled": False},
        stream=False
    )

    return extract_response_content(response)


# --------------------------------------------------
# BUILD V6 CRITERION PROMPT
# --------------------------------------------------

def build_v6_criterion_prompt(attempt, criterion):
    """
    Build a semantic evidence-evaluation prompt for one V6 criterion.

    The AI evaluates whether the employee's actual answer
    demonstrates each requirement. Python remains responsible
    for quotation validation and mark calculation.
    """

    rubric = attempt["rubric"]

    requirements = "\n".join(
        f"REQUIREMENT {index}: {item}"
        for index, item in enumerate(
            criterion["required_evidence"],
            start=1
        )
    )

    exclusions = "\n".join(
        f"EXCLUSION INDEX {index}: {item}"
        for index, item in enumerate(
            criterion["excludes"],
            start=1
        )
    )

    if not exclusions:
        exclusions = "No exclusions supplied."

    misconceptions = "\n".join(
        f"- {item}"
        for item in rubric["common_misconceptions"]
    )

    if not misconceptions:
        misconceptions = "None supplied."

    requirement_output_items = ",\n".join(
        (
            "{\n"
            f'        "requirement_index": {index},\n'
            '        "demonstrated": true,\n'
            '        "evidence_quote": "Exact quotation",\n'
            '        "reason": "Technical explanation"'
            "\n    }"
        )
        for index in range(
            1,
            len(criterion["required_evidence"]) + 1
        )
    )

    exclusion_output_items = ",\n".join(
        (
            "{\n"
            f'        "exclusion_index": {index},\n'
            '        "applies": false,\n'
            '        "evidence_quote": "",\n'
            '        "reason": "Technical explanation"'
            "\n    }"
        )
        for index in range(
            1,
            len(criterion["excludes"]) + 1
        )
    )

    return f"""
You are a strict but fair technical assessment evaluator.

Your task is to evaluate ONE V6 assessment criterion
against the employee's actual written answer.

You must evaluate demonstrated technical knowledge,
not keyword similarity or topic relevance.

==================================================
ASSESSMENT CONTEXT
==================================================

QUESTION:
{rubric['question']}

EXPECTED ANSWER:
{rubric['expected_answer']}

EMPLOYEE ANSWER:
{attempt['employee_answer']}

COMMON MISCONCEPTIONS:
{misconceptions}

==================================================
CRITERION TO EVALUATE
==================================================

Criterion ID:
{criterion['criterion_id']}

Category:
{criterion['category']}

Concept:
{criterion['concept']}

REQUIRED EVIDENCE:
{requirements}

EXCLUSIONS:
{exclusions}

==================================================
PART 1: REQUIREMENT-BY-REQUIREMENT EVALUATION
==================================================

Evaluate every required evidence item independently.

For each requirement, follow this reasoning procedure:

STEP A — UNDERSTAND THE REQUIREMENT

Identify the exact technical knowledge being assessed.

Determine whether the requirement asks for:
- A definition.
- A technical fact.
- A process or sequence.
- A cause-and-effect explanation.
- A comparison or contrast.
- An example or application.
- Another specific technical outcome.

Do not replace the requirement with a broader or easier question.

STEP B — IDENTIFY THE EMPLOYEE'S EVIDENCE

Identify the actual statement in the employee answer
that could demonstrate this requirement.

Do not use:
- The expected answer as employee evidence.
- Information from the question.
- Assumptions about what the employee probably knows.
- Evidence from a different requirement.

STEP C — CHECK SEMANTIC SUFFICIENCY

Ask:

Does the employee's statement communicate the complete
technical meaning required by this specific requirement?

A statement may be related to a topic without proving
the required knowledge.

Related terminology is NOT sufficient.

A statement that supports one part of a concept must
NOT automatically support a different part.

STEP D — MAKE THE DECISION

Set demonstrated=true only when the employee has
communicated the required technical meaning.

Otherwise:
- Set demonstrated=false.
- Return an empty evidence_quote.
- Explain what essential information is missing.

==================================================
PART 2: SPECIAL RULES FOR COMPARISONS
==================================================

Comparison requirements need special attention.

When a requirement asks the employee to compare,
contrast, or distinguish two approaches:

1. Identify the first approach.
2. Identify the second approach.
3. Identify the relationship or difference between them.
4. Check that the employee communicates that distinction.

Mentioning only one approach is insufficient.

Mentioning a benefit or property of one approach
does not automatically establish a comparison.

IMPORTANT EXAMPLE:

Requirement:
"Contrasts ML learning patterns from data with traditional
programming using rules explicitly written by developers."

Employee answer A:
"Machine learning learns patterns from data and improves
through experience."

Correct decision:
demonstrated=false

Reason:
The answer explains learning from data, but does not
compare it with traditional programming or explain
developer-written rules.

Employee answer B:
"Machine learning learns patterns from training data,
whereas traditional programming follows rules that
developers explicitly write."

Correct decision:
demonstrated=true

Reason:
The answer identifies both approaches and communicates
their relevant difference.

Employee answer C:
"Traditional programming uses instructions written
by developers."

Correct decision:
demonstrated=false

Reason:
The answer describes traditional programming but does
not explain the corresponding ML approach or the contrast.

Do not award a comparison requirement merely because
the answer contains words such as:
- data
- experience
- learning
- rules
- programming

The complete comparison must be communicated.

==================================================
PART 3: SEMANTIC EVIDENCE RULES
==================================================

1. Evaluate every requirement independently.

2. Accept technically correct equivalent wording.

3. Do not require exact wording or specific keywords.

4. Do not infer knowledge that the employee has
   not expressed.

5. Do not confuse a related statement with sufficient
   evidence.

6. Do not award evidence from another requirement.

7. Do not use the expected answer to fill gaps
   in the employee answer.

8. Do not penalize spelling or grammar when the
   technical meaning is clear.

9. Do not require examples unless the requirement
   explicitly asks for them.

10. A requirement must be fully demonstrated.
    Partial evidence is not sufficient.

11. When evidence is insufficient, return false.
    Do not guess or give the employee the benefit
    of an unsupported assumption.

12. A technically correct statement must be evaluated
    according to its meaning and relevance, not merely
    its similarity to the expected answer.

==================================================
PART 3A: COMPOUND REQUIREMENTS AND COMPLETE EVIDENCE
==================================================

Some requirements contain multiple necessary technical
components. Treat these as compound requirements.

1. Identify every necessary component of the requirement
   before deciding whether it is demonstrated.

2. Verify every necessary component independently against
   the employee's actual answer.

3. The requirement is demonstrated only when EVERY
   necessary component is communicated.

4. A relevant keyword, method name, example, or partial
   explanation does not prove the complete requirement.

5. Never invent a missing explanation, justification,
   technical consequence, or relationship.

6. A quotation must directly support the complete
   technical meaning being evaluated. The existence of
   an exact quotation does not establish semantic sufficiency.

7. If even one necessary component is missing:
   - Set demonstrated=false.
   - Return an empty evidence_quote.
   - Explain which necessary component is missing.

IMPORTANT COUNTRY ENCODING EXAMPLE:

Requirement:
"States that One-Hot Encoding is used for categories
without order and explains it avoids implying order."

Employee answer:
"I'd use One-Hot Encoding for Country, creating separate
binary columns for USA, Canada, and UK."

Correct decision:
demonstrated=false

Reason:
The answer names One-Hot Encoding and describes binary
columns, but does not explain that Country is nominal
data without a natural order or why the encoding avoids
implying an artificial numerical ordering.

Second requirement:
"Identifies that assigning numbers such as 1, 2, and 3
might make the model think one category is numerically
larger than another."

Employee answer:
"Label encoding is sometimes used for tree models."

Correct decision:
demonstrated=false

Reason:
The answer mentions Label Encoding and tree models but
does not explain the risk of artificial numerical ordering.

Do not infer either missing explanation from the question,
expected answer, method name, or general technical knowledge.

==================================================
==================================================
PART 4: EXCLUSION EVALUATION
==================================================

Evaluate every exclusion independently.

Each exclusion has a fixed index.

For every exclusion:

1. Evaluate only the exclusion associated with that index.

2. Determine whether the employee actually demonstrates
   the specific insufficient pattern or misconception.

3. Missing information alone does not prove an unrelated
   misconception.

4. Do not transfer an explanation from one exclusion
   to another.

5. If the exclusion applies, provide an exact quotation
   demonstrating that specific pattern.

6. If it does not apply, return an empty quotation.

7. Preserve all exclusion indexes and their original order.

8. Evaluate positive requirements and exclusions independently.

   Demonstrating a positive requirement does not cancel
   an independently asserted misconception.

   An exclusion based only on missing or insufficient
   positive evidence may be prevented by evidence that
   satisfies the corresponding requirement.

   This exception does not apply to an exclusion describing
   an independently asserted misconception.

9. Do not invent or paraphrase evidence quotations.

==================================================
PART 4A: SELF-CORRECTION, REJECTION AND
CONTRADICTION RESOLUTION
==================================================

Evaluate the employee's statements in their full context.
Do not evaluate isolated phrases without considering
whether the employee later corrects, rejects, or reaffirms
the statement.

1. CLEAR SELF-CORRECTION

If the employee clearly acknowledges an earlier
misconception and explicitly corrects it, evaluate
the corrected final position.

Do not automatically apply an exclusion merely because
the earlier misconception appears in the answer.

The correction must be clear and technically meaningful.
A vague statement such as "I was wrong" without a clear
corrected explanation is not sufficient by itself.

2. LATER CORRECT STATEMENT WITHOUT CLEAR CORRECTION

A later technically correct statement does not
automatically erase an earlier contradictory statement.

If the employee expresses both positions and does not
clearly resolve the contradiction, do not assume that
the correct statement represents their final understanding.

Evaluate whether the required evidence is clearly
demonstrated despite the contradiction.

3. UNRESOLVED CONTRADICTIONS

When the answer contains conflicting statements
that remain unresolved:

- Do not infer that the employee understands the concept.
- Do not treat an unsupported correct statement as
  an automatic correction.
- Mark a requirement false when the contradiction
  prevents the required knowledge from being clearly
  demonstrated.
- Apply an exclusion only when the corresponding
  misconception is actually expressed or affirmed.

4. REJECTED MISCONCEPTIONS

A misconception mentioned only as something the employee
rejects, corrects, questions, or identifies as incorrect
must not be treated as the employee's own belief.

A quotation, hypothetical example, or description of
someone else's misconception is not sufficient evidence
that the employee personally holds that misconception.

5. REJECTION IS NOT POSITIVE EVIDENCE

Rejecting or identifying a misconception as incorrect
may establish that the employee does not affirm that
specific misconception.

This may prevent the corresponding exclusion from
applying.

However, rejecting a misconception does not by itself
demonstrate the correct technical concept.

Do not award any positive requirement merely because
the employee says that a misconception is incorrect.

Evaluate every positive requirement independently.
Award it only when the employee provides the actual
technical evidence required by that requirement.

If the employee rejects a misconception without
providing the required technical explanation:

- Mark the corresponding exclusion false.
- Mark unsupported positive requirements false.
- Return empty evidence quotations for those
  undemonstrated requirements.

6. REAFFIRMATION AFTER CORRECTION

If the employee initially corrects a misconception
but later explicitly reaffirms that same misconception,
evaluate the reaffirmed position.

Do not treat the earlier correction as permanently
cancelling a later contradictory affirmation.

7. INDEPENDENT EXCLUSIONS

Evaluate each exclusion independently, even when
multiple misconceptions appear in the same answer.

Evidence that one misconception applies does not prove
that another misconception applies.

Evidence that one misconception is rejected does not
automatically establish that another misconception
is rejected.

8. EXACT EVIDENCE

Use only exact text from the employee's answer.

When a correction or rejection is relevant to the
decision, consider the complete relevant statement
rather than quoting only an isolated phrase.

Do not invent chronology, intentions, or corrections
that the employee has not clearly expressed.

==================================================
PART 4B: INDEPENDENT EVIDENCE EVALUATION
==================================================

1. Evaluate every positive requirement independently.

2. Award positive evidence only when the employee's
   statement directly demonstrates the required
   technical concept.

3. Evaluate meaning rather than relying on exact keywords.

   A clearly asserted semantic equivalent of a misconception
   must be treated as that misconception.

   For example, "both approaches are fundamentally identical"
   expresses the misconception that both approaches
   operate in the same way, even without using the word
   "identical" in the exact wording of the exclusion.

4. Generic statements about a topic do not demonstrate
   a more specific technical requirement.

   For example, saying that machine learning is a method
   used in artificial intelligence does not demonstrate
   that it learns patterns from data.

5. A directly demonstrated technical explanation remains
   positive evidence even when the employee separately
   asserts a misconception.

6. An independently asserted misconception may still
   activate its corresponding exclusion.

7. Do not infer missing technical explanations,
   corrections, or beliefs.

8. A question, hypothetical example, quotation, or rejected
   misconception must not be treated as an affirmed belief
   without clear evidence that the employee adopts it.

==================================================
PART 5: QUOTATION REQUIREMENTS
==================================================

For every demonstrated requirement:

- Return a short, exact, continuous quotation from
  the employee's answer.
- The quotation must directly support the requirement.
- A quotation containing only related terminology
  is not sufficient.

For every undemonstrated requirement:

- Return an empty string.

For every applicable exclusion:

- Return an exact quotation showing that exclusion.

For every non-applicable exclusion:

- Return an empty string.

Never invent, rewrite, or paraphrase a quotation.

==================================================
PART 6: FINAL DECISION
==================================================

Evaluate all requirements and exclusions separately.

The criterion is demonstrated only when:

- Every required evidence item is demonstrated.
- No applicable exclusion contradicts the demonstrated
  criterion.

Do not calculate marks or scores.

Python calculates all marks deterministically.

==================================================
OUTPUT FORMAT
==================================================

Return ONLY valid JSON.

Use exactly this structure:

{{
    "criterion_id": "{criterion['criterion_id']}",
    "requirement_results": [
{requirement_output_items}
    ],
    "exclusion_results": [
{exclusion_output_items}
    ],
    "reason": "Overall technical explanation of the criterion decision"
}}

STRICT OUTPUT REQUIREMENTS:

1. Return exactly {len(criterion['required_evidence'])} requirement results.
2. Return exactly {len(criterion['excludes'])} exclusion results.
3. Use requirement indexes from 1 to {len(criterion['required_evidence'])}.
4. Use exclusion indexes from 1 to {len(criterion['excludes'])}.
5. Preserve the original criterion ID.
6. Preserve the original order of requirements and exclusions.
7. Never omit or duplicate a result.
8. Never add extra fields.
9. Use true/false JSON booleans, not strings.
10. Use an empty string when evidence is insufficient.
11. Return no Markdown fences or introductory text.
"""



# --------------------------------------------------
# PARSE V6 REQUIREMENT RESULT
# --------------------------------------------------

def parse_v6_requirement_result(
    item,
    expected_index,
    employee_answer
):
    if not isinstance(item, dict):
        raise ValueError(
            "Requirement result must be an object."
        )

    required_fields = {
        "requirement_index",
        "demonstrated",
        "evidence_quote",
        "reason"
    }

    if set(item.keys()) != required_fields:
        raise ValueError(
            "Requirement result contains invalid fields."
        )

    if (
        type(item["requirement_index"]) is not int
        or item["requirement_index"] != expected_index
    ):
        raise ValueError(
            "Requirement result index does not match."
        )

    demonstrated = item["demonstrated"]
    evidence_quote = item["evidence_quote"]
    reason = item["reason"]

    if not isinstance(demonstrated, bool):
        raise ValueError(
            "Requirement demonstrated must be a boolean."
        )

    validate_exact_quote(
        employee_answer,
        evidence_quote,
        demonstrated,
        f"Requirement {expected_index}"
    )

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "Requirement result needs a reason."
        )

    return {
        "requirement_index": expected_index,
        "demonstrated": demonstrated,
        "evidence_quote": evidence_quote,
        "reason": reason.strip(),
        "quote_present": bool(evidence_quote.strip())
    }


# --------------------------------------------------
# PARSE V6 EXCLUSION RESULT
# --------------------------------------------------

def parse_v6_exclusion_result(
    item,
    expected_index,
    employee_answer
):
    if not isinstance(item, dict):
        raise ValueError(
            "Exclusion result must be an object."
        )

    required_fields = {
        "exclusion_index",
        "applies",
        "evidence_quote",
        "reason"
    }

    if set(item.keys()) != required_fields:
        raise ValueError(
            "Exclusion result contains invalid fields."
        )

    if (
        type(item["exclusion_index"]) is not int
        or item["exclusion_index"] != expected_index
    ):
        raise ValueError(
            "Exclusion result index does not match."
        )

    applies = item["applies"]
    evidence_quote = item["evidence_quote"]
    reason = item["reason"]

    if not isinstance(applies, bool):
        raise ValueError(
            "Exclusion applies must be a boolean."
        )

    validate_exact_quote(
        employee_answer,
        evidence_quote,
        applies,
        f"Exclusion {expected_index}"
    )

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "Exclusion result needs a reason."
        )

    return {
        "exclusion_index": expected_index,
        "applies": applies,
        "evidence_quote": evidence_quote,
        "reason": reason.strip(),
        "quote_present": bool(evidence_quote.strip())
    }


# --------------------------------------------------
# PARSE COMPLETE V6 CRITERION RESPONSE
# --------------------------------------------------

def parse_v6_criterion_response(
    response_text,
    criterion,
    employee_answer
):
    evaluation = parse_json_response(response_text)

    if not isinstance(evaluation, dict):
        raise ValueError(
            "V6 criterion evaluation must be an object."
        )

    required_fields = {
        "criterion_id",
        "requirement_results",
        "exclusion_results",
        "reason"
    }

    if set(evaluation.keys()) != required_fields:
        raise ValueError(
            "V6 criterion evaluation contains missing "
            "or unexpected fields."
        )

    # --------------------------------------------------
    # VALIDATE CRITERION ID
    # --------------------------------------------------

    if evaluation["criterion_id"] != criterion["criterion_id"]:
        raise ValueError(
            "Criterion ID does not match."
        )

    # --------------------------------------------------
    # VALIDATE RESULT LISTS
    # --------------------------------------------------

    raw_requirements = evaluation["requirement_results"]
    raw_exclusions = evaluation["exclusion_results"]

    if not isinstance(raw_requirements, list):
        raise ValueError(
            "Requirement results must be a list."
        )

    if not isinstance(raw_exclusions, list):
        raise ValueError(
            "Exclusion results must be a list."
        )

    expected_requirement_count = len(
        criterion["required_evidence"]
    )

    expected_exclusion_count = len(
        criterion["excludes"]
    )

    if len(raw_requirements) != expected_requirement_count:
        raise ValueError(
            "Incorrect number of requirement results."
        )

    if len(raw_exclusions) != expected_exclusion_count:
        raise ValueError(
            "Incorrect number of exclusion results."
        )

    # --------------------------------------------------
    # PARSE AND VALIDATE EACH REQUIREMENT
    # --------------------------------------------------

    parsed_requirements = []

    for index, item in enumerate(
        raw_requirements,
        start=1
    ):
        parsed_item = parse_v6_requirement_result(
            item,
            index,
            employee_answer
        )

        parsed_requirements.append(parsed_item)

    # --------------------------------------------------
    # PARSE AND VALIDATE EACH EXCLUSION
    # --------------------------------------------------

    parsed_exclusions = []

    for index, item in enumerate(
        raw_exclusions,
        start=1
    ):
        parsed_item = parse_v6_exclusion_result(
            item,
            index,
            employee_answer
        )

        parsed_exclusions.append(parsed_item)

    # --------------------------------------------------
    # VALIDATE OVERALL REASON
    # --------------------------------------------------

    reason = evaluation["reason"]

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "Criterion evaluation needs an overall reason."
        )

    # --------------------------------------------------
    # PYTHON DETERMINES CRITERION RESULT
    # --------------------------------------------------

    all_requirements_met = all(
        item["demonstrated"]
        for item in parsed_requirements
    )

    any_exclusion_applies = any(
        item["applies"]
        for item in parsed_exclusions
    )

    demonstrated = (
        all_requirements_met
        and not any_exclusion_applies
    )

    return {
        "criterion_id": criterion["criterion_id"],
        "requirement_results": parsed_requirements,
        "exclusion_results": parsed_exclusions,
        "all_requirements_met": all_requirements_met,
        "any_exclusion_applies": any_exclusion_applies,
        "demonstrated": demonstrated,
        "reason": reason.strip()
    }


# --------------------------------------------------
# BUILD LEGACY CRITERION PROMPT
# --------------------------------------------------

def build_legacy_criterion_prompt(attempt, criterion):
    rubric = attempt["rubric"]

    return f"""
Evaluate ONE technical learning criterion.

QUESTION:
{rubric['question']}

EXPECTED ANSWER:
{rubric['expected_answer']}

EMPLOYEE ANSWER:
{attempt['employee_answer']}

CRITERION:
ID: {criterion['criterion_id']}
Category: {criterion['category']}
Concept: {criterion['concept']}

Determine whether the employee demonstrates this concept.

Rules:
1. Accept technically correct equivalent wording.
2. Do not require exact wording.
3. Do not infer unexpressed knowledge.
4. Do not use the expected answer as evidence.
5. Do not use the question as evidence.
6. Evaluate only this criterion.
7. If demonstrated, provide an exact quotation.
8. If not demonstrated, use an empty quotation.
9. Never invent or paraphrase a quotation.

Return ONLY valid JSON:

{{
    "criterion_id": "{criterion['criterion_id']}",
    "demonstrated": true,
    "evidence_quote": "Exact quotation",
    "reason": "Brief explanation"
}}
"""


# --------------------------------------------------
# PARSE LEGACY CRITERION RESPONSE
# --------------------------------------------------

def parse_legacy_criterion_response(
    response_text,
    criterion,
    employee_answer
):
    evaluation = parse_json_response(response_text)

    if not isinstance(evaluation, dict):
        raise ValueError(
            "Legacy criterion evaluation must be an object."
        )

    required_fields = {
        "criterion_id",
        "demonstrated",
        "evidence_quote",
        "reason"
    }

    if set(evaluation.keys()) != required_fields:
        raise ValueError(
            "Legacy criterion evaluation contains invalid fields."
        )

    if evaluation["criterion_id"] != criterion["criterion_id"]:
        raise ValueError(
            "AI returned an incorrect criterion ID."
        )

    demonstrated = evaluation["demonstrated"]

    if not isinstance(demonstrated, bool):
        raise ValueError(
            "Demonstrated must be a boolean."
        )

    evidence_quote = evaluation["evidence_quote"]

    validate_exact_quote(
        employee_answer,
        evidence_quote,
        demonstrated,
        criterion["criterion_id"]
    )

    reason = evaluation["reason"]

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "Legacy criterion evaluation needs a reason."
        )

    return {
        "criterion_id": criterion["criterion_id"],
        "demonstrated": demonstrated,
        "evidence_quote": evidence_quote,
        "reason": reason.strip()
    }
    # --------------------------------------------------
# GENERATE ONE CRITERION EVALUATION
# --------------------------------------------------

def generate_single_criterion_evaluation(
    client,
    attempt,
    criterion
):
    if criterion["criterion_version"] == "V6":
        prompt = build_v6_criterion_prompt(
            attempt,
            criterion
        )
    else:
        prompt = build_legacy_criterion_prompt(
            attempt,
            criterion
        )

    last_error = None

    for attempt_number in range(MAX_CRITERION_RETRIES + 1):
        try:
            response_text = request_ai_json(
                client,
                prompt,
                (
                    "You are a technically accurate and fair "
                    "assessment evaluator. Evaluate only the "
                    "specified criterion. Accept technically "
                    "correct equivalent explanations. Never "
                    "invent evidence quotations. Return valid "
                    "JSON only."
                )
            )

            if criterion["criterion_version"] == "V6":
                parsed = parse_v6_criterion_response(
                    response_text,
                    criterion,
                    attempt["employee_answer"]
                )

                demonstrated = parsed["demonstrated"]

                return {
                    "criterion_id": criterion["criterion_id"],
                    "category": criterion["category"],
                    "concept": criterion["concept"],
                    "maximum_marks": criterion["maximum_marks"],
                    "criterion_version": "V6",
                    "demonstrated": demonstrated,
                    "awarded_marks": (
                        criterion["maximum_marks"]
                        if demonstrated
                        else 0
                    ),
                    "requirement_results": (
                        parsed["requirement_results"]
                    ),
                    "exclusion_results": (
                        parsed["exclusion_results"]
                    ),
                    "all_requirements_met": (
                        parsed["all_requirements_met"]
                    ),
                    "any_exclusion_applies": (
                        parsed["any_exclusion_applies"]
                    ),
                    "evidence_quote": None,
                    "reason": parsed["reason"],
                    "evidence_validated": True,
                    "semantic_assessment": "AI evaluated",
                    "marking_method": "Python"
                }

            parsed = parse_legacy_criterion_response(
                response_text,
                criterion,
                attempt["employee_answer"]
            )

            demonstrated = parsed["demonstrated"]

            return {
                "criterion_id": criterion["criterion_id"],
                "category": criterion["category"],
                "concept": criterion["concept"],
                "maximum_marks": criterion["maximum_marks"],
                "criterion_version": "Legacy",
                "demonstrated": demonstrated,
                "awarded_marks": (
                    criterion["maximum_marks"]
                    if demonstrated
                    else 0
                ),
                "requirement_results": [],
                "exclusion_results": [],
                "all_requirements_met": None,
                "any_exclusion_applies": None,
                "evidence_quote": parsed["evidence_quote"],
                "reason": parsed["reason"],
                "evidence_validated": True,
                "semantic_assessment": "AI evaluated",
                "marking_method": "Python"
            }

        except AIRefusalError:
            raise

        except (AIResponseValidationError, ValueError, NoResponseError) as error:
            last_error = error

            if attempt_number < MAX_CRITERION_RETRIES:
                print(
                    f"Retrying {criterion['criterion_id']}..."
                )

        except OpenRouterError as error:
            last_error = error
            response = getattr(error, "raw_response", None)
            status_code = getattr(response, "status_code", None)

            if status_code == 503 and attempt_number < MAX_CRITERION_RETRIES:
                print(
                    f"Retrying {criterion['criterion_id']}..."
                )
                continue

            raise

        except Exception:
            raise

    raise ValueError(
        f"Could not evaluate criterion "
        f"{criterion['criterion_id']} after retry. "
        f"Last error: {last_error}"
    )


# --------------------------------------------------
# GENERATE COMPLETE RUBRIC EVALUATION
# --------------------------------------------------

def generate_rubric_evaluation(client, attempt):
    rubric = attempt["rubric"]

    if rubric is None:
        raise ValueError(
            "Structured rubric is not available."
        )

    criterion_results = []

    print(
        "\nStarting V6 evidence-requirement evaluation..."
    )

    for index, criterion in enumerate(
        rubric["criteria"],
        start=1
    ):
        print(
            f"\nEvaluating criterion {index}/"
            f"{len(rubric['criteria'])}: "
            f"{criterion['criterion_id']}"
        )

        result = generate_single_criterion_evaluation(
            client,
            attempt,
            criterion
        )

        criterion_results.append(result)

        print(
            f"Demonstrated: {result['demonstrated']}"
        )

        if result["criterion_version"] == "V6":
            for requirement in result["requirement_results"]:
                print(
                    f"  Requirement "
                    f"{requirement['requirement_index']}: "
                    f"{requirement['demonstrated']}"
                )

                if requirement["evidence_quote"]:
                    print(
                        f"    Evidence: "
                        f"{requirement['evidence_quote']}"
                    )

            for exclusion in result["exclusion_results"]:
                print(
                    f"  Exclusion "
                    f"{exclusion['exclusion_index']} applies: "
                    f"{exclusion['applies']}"
                )

                if exclusion["evidence_quote"]:
                    print(
                        f"    Evidence: "
                        f"{exclusion['evidence_quote']}"
                    )

        else:
            if result["evidence_quote"]:
                print(
                    f"Evidence: {result['evidence_quote']}"
                )

        print(
            f"Python-calculated marks: "
            f"{result['awarded_marks']}/"
            f"{result['maximum_marks']}"
        )

        print(f"Reason: {result['reason']}")

    # --------------------------------------------------
    # PYTHON CALCULATES FINAL SCORE
    # --------------------------------------------------

    total_awarded = sum(
        item["awarded_marks"]
        for item in criterion_results
    )

    total_possible = sum(
        item["maximum_marks"]
        for item in criterion_results
    )

    if total_possible != EXPECTED_RUBRIC_TOTAL:
        raise ValueError(
            f"Rubric total is {total_possible}; "
            f"expected {EXPECTED_RUBRIC_TOTAL}."
        )

    if not MIN_SCORE <= total_awarded <= MAX_SCORE:
        raise ValueError(
            "Calculated score is outside permitted limits."
        )

    strengths = []
    areas_to_improve = []

    for item in criterion_results:
        description = (
            f"{item['concept']}: {item['reason']}"
        )

        if item["demonstrated"]:
            strengths.append(description)
        else:
            areas_to_improve.append(description)

    if not strengths:
        strengths.append(
            "No rubric criteria were fully demonstrated."
        )

    if not areas_to_improve:
        areas_to_improve.append(
            "All rubric criteria were demonstrated. "
            "Continue practising to maintain consistency."
        )

    feedback = (
        f"You scored {total_awarded}/{total_possible}. "
        "Marks were calculated by Python using the stored "
        "criterion weights. V6 criteria require every listed "
        "evidence requirement to be demonstrated. Exclusion "
        "patterns are also checked. Review the criterion-level "
        "feedback to identify missing concepts."
    )

    reasoning = (
        "V6 evidence-requirement evaluation. The AI assessed "
        "each required evidence item and exclusion individually. "
        "Python validated every positive quotation against the "
        "employee's exact submitted answer and calculated the "
        "criterion marks. Exact quotation presence does not prove "
        "semantic entailment. The AI may still misclassify meaning, "
        "so evaluation quality must be measured against a manually "
        "labelled benchmark."
    )

    return {
        "score": float(total_awarded),
        "criterion_scores": criterion_results,
        "strengths": strengths,
        "areas_to_improve": areas_to_improve,
        "feedback": feedback,
        "reasoning": reasoning,
        "evaluation_type": EVALUATION_VERSION
    }


# --------------------------------------------------
# LEGACY GENERAL EVALUATION
# --------------------------------------------------

def build_legacy_evaluation_prompt(attempt):
    return f"""
You are an experienced technical instructor.

Evaluate the employee's answer fairly.

SKILL:
{attempt['skill_name']}

OBJECTIVE:
{attempt['objective_name']}

DIFFICULTY:
{attempt['difficulty_level']}

QUESTION:
{attempt['question_text']}

EMPLOYEE ANSWER:
{attempt['employee_answer']}

Evaluate technical correctness, understanding,
completeness and relevance.

SCORING:
90-100: Correct and complete.
70-89: Mostly correct.
50-69: Partially correct.
25-49: Limited understanding.
0-24: Incorrect or substantially irrelevant.

Accept equivalent wording.
Do not penalize harmless grammar mistakes.
Give constructive feedback.
Do not claim mastery of the entire objective.

Return ONLY valid JSON:

{{
    "score": 85,
    "strengths": ["Correct concept"],
    "areas_to_improve": ["Missing concept"],
    "feedback": "Constructive feedback.",
    "reasoning": "Reason for the score."
}}
"""


def parse_legacy_evaluation_response(response_text):
    evaluation = parse_json_response(response_text)

    if not isinstance(evaluation, dict):
        raise ValueError(
            "Legacy evaluation must be a JSON object."
        )

    required_fields = {
        "score",
        "strengths",
        "areas_to_improve",
        "feedback",
        "reasoning"
    }

    if set(evaluation.keys()) != required_fields:
        raise ValueError(
            "Legacy evaluation contains missing or unexpected fields."
        )

    score = evaluation["score"]

    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not MIN_SCORE <= score <= MAX_SCORE
    ):
        raise ValueError(
            "Score must be between 0 and 100."
        )

    for field in ("strengths", "areas_to_improve"):
        if not isinstance(evaluation[field], list):
            raise ValueError(
                f"{field} must be a list."
            )

        if not all(
            isinstance(item, str) and item.strip()
            for item in evaluation[field]
        ):
            raise ValueError(
                f"{field} must contain non-empty strings."
            )

    for field in ("feedback", "reasoning"):
        if (
            not isinstance(evaluation[field], str)
            or not evaluation[field].strip()
        ):
            raise ValueError(
                f"{field} must be non-empty text."
            )

    evaluation["score"] = float(score)
    evaluation["evaluation_type"] = "General - Legacy"

    return evaluation


def generate_legacy_evaluation(client, attempt):
    prompt = build_legacy_evaluation_prompt(attempt)

    response_text = request_ai_json(
        client,
        prompt,
        (
            "You are a fair and technically accurate "
            "learning assessment evaluator."
        )
    )

    return parse_legacy_evaluation_response(response_text)


# --------------------------------------------------
# GENERATE AI EVALUATION
# --------------------------------------------------

def generate_ai_evaluation(client, attempt):
    if attempt["rubric"] is not None:
        return generate_rubric_evaluation(
            client,
            attempt
        )

    return generate_legacy_evaluation(
        client,
        attempt
    )


# --------------------------------------------------
# SAVE EVALUATION
# --------------------------------------------------


def validate_evaluation_for_persistence(evaluation):
    """
    Validate and normalize an evaluation before it can be persisted.

    Returns a deep copy so the caller's original evaluation is not mutated.
    Supports current V6 evaluations and legacy evaluation records.
    """

    if not isinstance(evaluation, dict):
        raise ValueError("Evaluation must be a dictionary.")

    required_fields = {
        "score",
        "strengths",
        "areas_to_improve",
        "feedback",
        "reasoning",
    }

    missing_fields = required_fields - set(evaluation.keys())
    if missing_fields:
        raise ValueError(
            "Evaluation is missing required fields: "
            + ", ".join(sorted(missing_fields))
        )

    score = evaluation["score"]

    score_is_finite = False

    if (
        not isinstance(score, bool)
        and isinstance(score, (int, float))
    ):
        try:
            score_is_finite = math.isfinite(score)
        except (OverflowError, TypeError, ValueError):
            score_is_finite = False

    if (
        not score_is_finite
        or not MIN_SCORE <= score <= MAX_SCORE
    ):
        raise ValueError("Cannot save an invalid evaluation score.")

    for field_name in ("strengths", "areas_to_improve"):
        value = evaluation[field_name]

        if not isinstance(value, list):
            raise ValueError(
                f"{field_name} must be a list of non-empty strings."
            )

        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"Every item in {field_name} must be a non-empty string."
                )

    for field_name in ("feedback", "reasoning"):
        value = evaluation[field_name]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{field_name} must be a non-empty string."
            )

    evaluation_type = evaluation.get("evaluation_type", "General")

    allowed_evaluation_types = {
        EVALUATION_VERSION,
        "General",
        "General - Legacy",
    }

    if (
        not isinstance(evaluation_type, str)
        or evaluation_type not in allowed_evaluation_types
    ):
        raise ValueError("Invalid evaluation type.")

    has_criteria = "criterion_scores" in evaluation
    criterion_scores = evaluation.get("criterion_scores")

    if evaluation_type == EVALUATION_VERSION and not has_criteria:
        raise ValueError(
            "V6 evaluations must contain criterion_scores."
        )

    if has_criteria:
        if not isinstance(criterion_scores, list):
            raise ValueError("criterion_scores must be a list.")

        if not criterion_scores:
            raise ValueError("criterion_scores cannot be empty.")

    normalized = copy.deepcopy(evaluation)
    normalized["score"] = float(score)
    normalized["evaluation_type"] = evaluation_type

    if not has_criteria:
        return normalized

    total_maximum_marks = 0
    total_awarded_marks = 0

    criterion_required_fields = {
        "criterion_id",
        "category",
        "concept",
        "maximum_marks",
        "criterion_version",
        "demonstrated",
        "awarded_marks",
        "requirement_results",
        "exclusion_results",
        "all_requirements_met",
        "any_exclusion_applies",
        "evidence_quote",
        "reason",
        "evidence_validated",
        "semantic_assessment",
        "marking_method",
    }

    def validate_non_empty_string(value, field_name):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Criterion {field_name} must be a non-empty string."
            )

    def validate_nested_result(
        result,
        index,
        index_field,
        decision_field,
        label,
    ):
        if not isinstance(result, dict):
            raise ValueError(
                f"{label} result must be a dictionary."
            )

        nested_required = {
            index_field,
            decision_field,
            "evidence_quote",
        }

        if not nested_required.issubset(result.keys()):
            raise ValueError(
                f"{label} result is missing required fields."
            )

        result_index = result[index_field]

        if (
            isinstance(result_index, bool)
            or not isinstance(result_index, int)
            or result_index != index
        ):
            raise ValueError(
                f"{label} result indexes must be sequential positive integers."
            )

        decision = result[decision_field]

        if not isinstance(decision, bool):
            raise ValueError(
                f"{label} result decision must be a boolean."
            )

        quote = result["evidence_quote"]

        if not isinstance(quote, str):
            raise ValueError(
                f"{label} evidence_quote must be a string."
            )

        if decision and not quote.strip():
            raise ValueError(
                f"Positive {label} results require an evidence quote."
            )

        if not decision and quote.strip():
            raise ValueError(
                f"Negative {label} results must not contain an evidence quote."
            )

        if "reason" in result:
            validate_non_empty_string(
                result["reason"],
                f"{label} reason",
            )

        if "quote_present" in result:
            quote_present = result["quote_present"]

            if not isinstance(quote_present, bool):
                raise ValueError(
                    f"{label} quote_present must be a boolean."
                )

            if quote_present != bool(quote.strip()):
                raise ValueError(
                    f"{label} quote_present does not match evidence_quote."
                )

    for criterion_number, criterion in enumerate(
        normalized["criterion_scores"],
        start=1,
    ):
        if not isinstance(criterion, dict):
            raise ValueError("Every criterion must be a dictionary.")

        missing_criterion_fields = (
            criterion_required_fields - set(criterion.keys())
        )

        if missing_criterion_fields:
            raise ValueError(
                f"Criterion {criterion_number} is missing required fields: "
                + ", ".join(sorted(missing_criterion_fields))
            )

        for field_name in (
            "criterion_id",
            "category",
            "concept",
            "criterion_version",
            "reason",
            "semantic_assessment",
            "marking_method",
        ):
            validate_non_empty_string(
                criterion[field_name],
                field_name,
            )

        maximum_marks = criterion["maximum_marks"]
        awarded_marks = criterion["awarded_marks"]

        if (
            isinstance(maximum_marks, bool)
            or not isinstance(maximum_marks, int)
            or maximum_marks <= 0
        ):
            raise ValueError(
                "Criterion maximum_marks must be a positive integer."
            )

        if (
            isinstance(awarded_marks, bool)
            or not isinstance(awarded_marks, int)
            or not 0 <= awarded_marks <= maximum_marks
        ):
            raise ValueError(
                "Criterion awarded_marks must be a valid integer."
            )

        demonstrated = criterion["demonstrated"]

        if not isinstance(demonstrated, bool):
            raise ValueError(
                "Criterion demonstrated must be a boolean."
            )

        expected_awarded_marks = maximum_marks if demonstrated else 0

        if awarded_marks != expected_awarded_marks:
            raise ValueError(
                "Criterion marks must match its demonstrated status."
            )

        if not isinstance(criterion["evidence_validated"], bool):
            raise ValueError(
                "Criterion evidence_validated must be a boolean."
            )

        requirement_results = criterion["requirement_results"]
        exclusion_results = criterion["exclusion_results"]

        if not isinstance(requirement_results, list):
            raise ValueError(
                "Criterion requirement_results must be a list."
            )

        if not isinstance(exclusion_results, list):
            raise ValueError(
                "Criterion exclusion_results must be a list."
            )

        criterion_version = criterion["criterion_version"]

        if criterion_version not in ("V6", "Legacy"):
            raise ValueError("Unsupported criterion version.")

        if criterion_version == "V6":
            all_requirements_met = criterion["all_requirements_met"]
            any_exclusion_applies = criterion["any_exclusion_applies"]

            if not isinstance(all_requirements_met, bool):
                raise ValueError(
                    "V6 all_requirements_met must be a boolean."
                )

            if not isinstance(any_exclusion_applies, bool):
                raise ValueError(
                    "V6 any_exclusion_applies must be a boolean."
                )

            if criterion["evidence_quote"] is not None:
                raise ValueError(
                    "V6 criterion evidence_quote must be None."
                )

            if not requirement_results:
                raise ValueError(
                    "V6 criteria must contain requirement results."
                )

            for index, result in enumerate(
                requirement_results,
                start=1,
            ):
                validate_nested_result(
                    result,
                    index,
                    "requirement_index",
                    "demonstrated",
                    "requirement",
                )

            for index, result in enumerate(
                exclusion_results,
                start=1,
            ):
                validate_nested_result(
                    result,
                    index,
                    "exclusion_index",
                    "applies",
                    "exclusion",
                )

            calculated_all_requirements_met = all(
                result["demonstrated"]
                for result in requirement_results
            )

            calculated_any_exclusion_applies = any(
                result["applies"]
                for result in exclusion_results
            )

            if (
                all_requirements_met
                != calculated_all_requirements_met
            ):
                raise ValueError(
                    "V6 all_requirements_met does not match requirement results."
                )

            if (
                any_exclusion_applies
                != calculated_any_exclusion_applies
            ):
                raise ValueError(
                    "V6 any_exclusion_applies does not match exclusion results."
                )

            calculated_demonstrated = (
                calculated_all_requirements_met
                and not calculated_any_exclusion_applies
            )

            if demonstrated != calculated_demonstrated:
                raise ValueError(
                    "V6 demonstrated status does not match its evidence results."
                )

        else:
            if requirement_results or exclusion_results:
                raise ValueError(
                    "Legacy criteria must not contain V6 requirement or exclusion results."
                )

            if (
                criterion["all_requirements_met"] is not None
                or criterion["any_exclusion_applies"] is not None
            ):
                raise ValueError(
                    "Legacy criterion summary flags must be None."
                )

            evidence_quote = criterion["evidence_quote"]

            if not isinstance(evidence_quote, str):
                raise ValueError(
                    "Legacy criterion evidence_quote must be a string."
                )

            if demonstrated and not evidence_quote.strip():
                raise ValueError(
                    "Demonstrated legacy criteria require an evidence quote."
                )

            if not demonstrated and evidence_quote.strip():
                raise ValueError(
                    "Undemonstrated legacy criteria must not contain an evidence quote."
                )

        total_maximum_marks += maximum_marks
        total_awarded_marks += awarded_marks

    if total_maximum_marks != EXPECTED_RUBRIC_TOTAL:
        raise ValueError(
            "Criterion maximum marks must total "
            f"{EXPECTED_RUBRIC_TOTAL}."
        )

    if total_awarded_marks != normalized["score"]:
        raise ValueError(
            "Total criterion awarded marks must match the evaluation score."
        )

    return normalized


def save_practice_evaluation(
    attempt_id,
    employee_id,
    evaluation
):
    validate_positive_integer(attempt_id, "Attempt ID")
    validate_positive_integer(employee_id, "Employee ID")

    validated_evaluation = validate_evaluation_for_persistence(
        evaluation
    )

    score = validated_evaluation["score"]

    feedback_data = {
        "strengths": validated_evaluation["strengths"],
        "areas_to_improve": validated_evaluation["areas_to_improve"],
        "feedback": validated_evaluation["feedback"],
        "reasoning": validated_evaluation["reasoning"],
        "evaluation_type": validated_evaluation["evaluation_type"],
    }

    if "criterion_scores" in validated_evaluation:
        feedback_data["criterion_scores"] = (
            validated_evaluation["criterion_scores"]
        )

    feedback = json.dumps(
        feedback_data,
        ensure_ascii=False,
        allow_nan=False,
    )

    connection = get_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")

        cursor = connection.execute(
            """
            UPDATE practice_attempts

            SET
                evaluation_status = 'Evaluated',
                score = ?,
                feedback = ?,
                evaluated_at = CURRENT_TIMESTAMP

            WHERE attempt_id = ?
            AND employee_id = ?
            AND evaluation_status = 'Pending'
            """,
            (
                score,
                feedback,
                attempt_id,
                employee_id
            )
        )

        if cursor.rowcount != 1:
            raise ValueError(
                "Attempt could not be updated. "
                "It may already have been evaluated."
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

def evaluate_practice_attempt(attempt_id, employee_id):
    attempt = get_pending_attempt(
        attempt_id,
        employee_id
    )

    api_key = get_api_key()

    with OpenRouter(api_key=api_key) as client:
        evaluation = generate_ai_evaluation(
            client,
            attempt
        )

    # No database update occurs until all criterion evaluations
    # and final score validations have succeeded.
    save_practice_evaluation(
        attempt_id,
        employee_id,
        evaluation
    )

    connection = get_connection()

    try:
        row = connection.execute(
            """
            SELECT *
            FROM practice_attempts
            WHERE attempt_id = ?
            AND employee_id = ?
            """,
            (attempt_id, employee_id)
        ).fetchone()

        if row is None:
            raise ValueError(
                "Could not retrieve saved evaluation."
            )

        result = dict(row)

        result["feedback"] = json.loads(
            result["feedback"]
        )

        return result

    finally:
        connection.close()


# --------------------------------------------------
# DISPLAY EVALUATION
# --------------------------------------------------

def display_evaluation(result):
    feedback = result["feedback"]

    print("\n" + "=" * 75)
    print("WORKMATE AI - PRACTICE EVALUATION")
    print("=" * 75)

    print(f"\nAttempt ID: {result['attempt_id']}")

    print("\nQUESTION")
    print(result["question_text"])

    print("\nEMPLOYEE ANSWER")
    print(result["employee_answer"])

    print("\nEVALUATION")
    print("-" * 75)

    print(f"Score: {result['score']}/100")
    print(f"Status: {result['evaluation_status']}")

    print(
        "Evaluation Type:",
        feedback.get("evaluation_type", "General")
    )

    if feedback.get("criterion_scores"):
        print("\nCRITERION-LEVEL RESULTS")
        print("-" * 75)

        for item in feedback["criterion_scores"]:
            print(f"\nCriterion: {item['criterion_id']}")
            print(f"Version: {item['criterion_version']}")
            print(f"Category: {item['category']}")
            print(f"Concept: {item['concept']}")

            if item["criterion_version"] == "V6":
                print("\nRequired evidence:")

                for requirement in item["requirement_results"]:
                    print(
                        f"  {requirement['requirement_index']}. "
                        f"Demonstrated: "
                        f"{requirement['demonstrated']}"
                    )

                    if requirement["evidence_quote"]:
                        print(
                            f"     Evidence: "
                            f"{requirement['evidence_quote']}"
                        )

                    print(
                        f"     Reason: {requirement['reason']}"
                    )

                print("\nExclusions:")

                if not item["exclusion_results"]:
                    print("  None.")

                for exclusion in item["exclusion_results"]:
                    print(
                        f"  {exclusion['exclusion_index']}. "
                        f"Applies: {exclusion['applies']}"
                    )

                    if exclusion["evidence_quote"]:
                        print(
                            f"     Evidence: "
                            f"{exclusion['evidence_quote']}"
                        )

                    print(
                        f"     Reason: {exclusion['reason']}"
                    )

                print(
                    "All requirements met:",
                    item["all_requirements_met"]
                )

                print(
                    "Any exclusion applies:",
                    item["any_exclusion_applies"]
                )

            elif item["evidence_quote"]:
                print(
                    f"Evidence: {item['evidence_quote']}"
                )

            print(
                f"\nDemonstrated: {item['demonstrated']}"
            )

            print(
                f"Python-calculated marks: "
                f"{item['awarded_marks']}/"
                f"{item['maximum_marks']}"
            )

            print(f"Reason: {item['reason']}")

            print(
                "Quotation presence validated:",
                item["evidence_validated"]
            )

    print("\nSTRENGTHS")

    for item in feedback["strengths"]:
        print(f"- {item}")

    print("\nAREAS TO IMPROVE")

    for item in feedback["areas_to_improve"]:
        print(f"- {item}")

    print("\nFEEDBACK")
    print(feedback["feedback"])

    print("\nSCORING REASONING")
    print(feedback["reasoning"])

    print("\n" + "=" * 75)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    EMPLOYEE_ID = 1

    try:
        pending_attempt_id = get_next_pending_attempt_id(
            employee_id=EMPLOYEE_ID
        )

        if pending_attempt_id is None:
            print(
                "\nNo pending practice attempts found "
                f"for employee {EMPLOYEE_ID}."
            )

        else:
            print(
                f"\nNext pending attempt: {pending_attempt_id}"
            )

            result = evaluate_practice_attempt(
                attempt_id=pending_attempt_id,
                employee_id=EMPLOYEE_ID
            )

            display_evaluation(result)

    except Exception as error:
        print("\nPractice evaluation failed:")
        print(error)