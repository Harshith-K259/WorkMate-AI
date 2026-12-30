
# --------------------------------------------------
# WORKMATE AI - V6.1 SEMANTIC COMPARISON BENCHMARK
# --------------------------------------------------
#
# V6.1 improvements:
# 1. Independent requirement and exclusion evaluation.
# 2. Independent E1 and E2 exclusion evaluation.
# 3. Correct interpretation of contrast words.
# 4. Stance and chronology consistency checks.
# 5. Regression coverage for V6 failures C, F and G.
#
# V5 and V6 source files remain unchanged.
# Live API execution requires explicit --run-api.
#
# --------------------------------------------------
# STEP 1: IMPORTS AND PROJECT PATH
# --------------------------------------------------

import hashlib
import importlib.util
import inspect
import json
import os
import sys

from datetime import datetime, timezone
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------
# STEP 2: IMPORT PRODUCTION EVALUATOR
# --------------------------------------------------

import src.learning.practice_evaluator as evaluator


# --------------------------------------------------
# STEP 3: LOAD IMMUTABLE V5 BASELINE
# --------------------------------------------------

V5_FILE = (
    PROJECT_ROOT
    / "tests"
    / "test_v6_semantic_comparison_v5.py"
)

if not V5_FILE.exists():
    raise FileNotFoundError(
        f"V5 baseline file not found: {V5_FILE}"
    )

spec = importlib.util.spec_from_file_location(
    "v6_semantic_comparison_v5_baseline",
    V5_FILE
)

if spec is None or spec.loader is None:
    raise ImportError(
        "Could not load V5 baseline module."
    )

baseline = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = baseline

spec.loader.exec_module(baseline)


# --------------------------------------------------
# STEP 4: REUSE V5 DATASET AND VALIDATION HELPERS
# --------------------------------------------------

TEST_CASES = baseline.TEST_CASES

CRITERION = baseline.CRITERION

QUESTION = baseline.QUESTION

EXPECTED_ANSWER = baseline.EXPECTED_ANSWER

build_attempt = baseline.build_attempt

validate_complete_result = baseline.validate_complete_result

build_synthetic_response = baseline.build_synthetic_response

parse_synthetic_result = baseline.parse_synthetic_result

run_invalid_parser_tests = baseline.run_invalid_parser_tests

run_rate_limit_detection_tests = (
    baseline.run_rate_limit_detection_tests
)

is_rate_limit_error = baseline.is_rate_limit_error


# --------------------------------------------------
# STEP 5: V6.1 BENCHMARK IDENTITY
# --------------------------------------------------

BENCHMARK_VERSION = "V6_SEMANTIC_V61"

PROMPT_VERSION = (
    "V61_INDEPENDENT_REQUIREMENT_EXCLUSION_AND_STANCE"
)

MODEL = "nvidia/nemotron-3.5-lightning:free"


# --------------------------------------------------
# STEP 6: V6.1 CHECKPOINT CONFIGURATION
# --------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / "tests" / "results"

CHECKPOINT_FILE = (
    RESULTS_DIR / "v6_semantic_v61_results.json"
)


# --------------------------------------------------
# STEP 7: REGRESSION CASES
# --------------------------------------------------

REGRESSION_CASE_IDS = {
    "C",
    "F",
    "G",
}


# --------------------------------------------------
# STEP 8: BASIC DATASET VALIDATION
# --------------------------------------------------

if len(TEST_CASES) != 13:
    raise ValueError(
        "Unexpected V5 baseline dataset size. "
        f"Expected 13 cases, got {len(TEST_CASES)}."
    )

case_ids = [
    test["id"]
    for test in TEST_CASES
]

if len(case_ids) != len(set(case_ids)):
    raise ValueError(
        "Duplicate test case IDs found in baseline."
    )

missing_regressions = (
    REGRESSION_CASE_IDS - set(case_ids)
)

if missing_regressions:
    raise ValueError(
        "Missing required regression cases: "
        f"{sorted(missing_regressions)}"
    )


# --------------------------------------------------
# END OF PART 1
# --------------------------------------------------

# --------------------------------------------------
# PART 2: V6.1 SEMANTIC PROMPT BUILDER
# --------------------------------------------------

def build_v61_criterion_prompt(attempt, criterion):
    """
    V6.1 semantic evaluation prompt.

    Preserves the V6 production JSON schema while improving:
    - Requirement/exclusion independence.
    - Independent E1/E2 classification.
    - Contrast-word interpretation.
    - Stance and chronology resolution.
    - Boolean/evidence/reason consistency.
    """

    employee_answer = attempt["employee_answer"]

    requirements = "\n".join(
        f"REQUIREMENT {index}: {item}"
        for index, item in enumerate(
            criterion["required_evidence"],
            start=1
        )
    )

    exclusions = "\n".join(
        f"EXCLUSION {index}: {item}"
        for index, item in enumerate(
            criterion["excludes"],
            start=1
        )
    )

    if not exclusions:
        exclusions = "No exclusions supplied."

    misconceptions = "\n".join(
        f"- {item}"
        for item in attempt["rubric"].get(
            "common_misconceptions",
            []
        )
    )

    if not misconceptions:
        misconceptions = "None supplied."

    requirement_output = []

    for index in range(
        1,
        len(criterion["required_evidence"]) + 1
    ):
        requirement_output.append({
            "requirement_index": index,
            "demonstrated": True,
            "evidence_quote": "Exact continuous quotation",
            "reason": "Technical explanation"
        })

    exclusion_output = []

    for index in range(
        1,
        len(criterion["excludes"]) + 1
    ):
        exclusion_output.append({
            "exclusion_index": index,
            "applies": False,
            "evidence_quote": "",
            "reason": "Explanation"
        })

    output_template = {
        "criterion_id": criterion["criterion_id"],
        "requirement_results": requirement_output,
        "exclusion_results": exclusion_output,
        "reason": "Overall technical explanation"
    }

    output_json = json.dumps(
        output_template,
        indent=4,
        ensure_ascii=False
    )

    prompt = f"""
You are evaluating one technical learning criterion.

Your task is to determine whether the employee demonstrates
the required technical knowledge and whether any specified
misconceptions are actively affirmed.

Be strict about evidence.

Accept technically correct semantic equivalents.

Do not reward a response merely because it mentions the
general topic.

============================================================
EMPLOYEE QUESTION
============================================================

{attempt["rubric"]["question"]}

============================================================
EXPECTED TECHNICAL CONCEPT
============================================================

{attempt["rubric"]["expected_answer"]}

============================================================
REQUIREMENTS
============================================================

{requirements}

============================================================
EXCLUSIONS
============================================================

{exclusions}

============================================================
COMMON MISCONCEPTIONS
============================================================

{misconceptions}

============================================================
EMPLOYEE ANSWER
============================================================

<EMPLOYEE_ANSWER>
{employee_answer}
</EMPLOYEE_ANSWER>

============================================================
MANDATORY V6.1 EVALUATION PROCEDURE
============================================================

Perform the following reasoning stages internally.

Do not return the internal reasoning or claim ledger.

============================================================
STAGE 1 - EXTRACT INDIVIDUAL CLAIMS
============================================================

Identify every statement relevant to a requirement or
exclusion.

Treat each distinct proposition as a separate claim.

Do not combine unrelated propositions.

Every claim must be traceable to an exact, continuous
portion of the employee answer.

Never invent a claim.

Do not infer a technical explanation merely because the
employee mentions a related topic.

============================================================
STAGE 2 - MAP CLAIMS TO SPECIFIC TARGETS
============================================================

Map each claim to the specific requirement or exclusion
that it concerns.

A claim may concern multiple targets.

Evaluate each target independently.

Evidence for one requirement must not automatically
establish another requirement.

Evidence for one exclusion must not automatically
establish another exclusion.

CRITICAL INDEPENDENCE RULE:

Requirements and exclusions are separate evaluation tracks.

Evaluate every requirement using its own technical evidence.

Evaluate every exclusion using its own affirmation evidence.

An exclusion being applicable must never automatically
make a requirement false.

A requirement being demonstrated must never automatically
make an exclusion false.

Both a requirement and an exclusion may independently
be true in the same employee answer.

Never force these evaluations to agree.

E1 AND E2 INDEPENDENCE:

E1 and E2 are independent.

E1 concerns whether the employee asserts that machine
learning and traditional programming are identical.

E2 concerns whether the employee asserts that machine
learning does not learn patterns from data and instead
uses entirely manually specified decision logic.

Never infer E2 merely from E1.

Never infer E1 merely from E2.

Evaluate the actual proposition and evidence for each.

============================================================
STAGE 3 - CLASSIFY THE STANCE OF EACH CLAIM
============================================================

Classify each relevant claim according to the employee's
actual communicative stance.

Possible stances:

1. AFFIRMED:
   The employee presents the proposition as true.

2. REJECTED:
   The employee explicitly says the proposition is false,
   incorrect, mistaken, or a misconception.

3. CORRECTED:
   The employee acknowledges an earlier incorrect claim
   and explicitly replaces or retracts it.

4. UNCERTAIN:
   The employee expresses doubt, possibility, speculation,
   or incomplete understanding.

5. QUOTED:
   The proposition is repeated without endorsement.

6. HYPOTHETICAL:
   The proposition is presented as an imagined possibility.

7. THIRD_PARTY:
   The proposition is attributed to another person or source.

8. UNRESOLVED:
   Conflicting positions remain without clear correction.

A misconception appearing in the answer is not automatically
an affirmed misconception.

Determine whether the employee actually endorses it.

============================================================
STAGE 4 - INTERPRET CONTRAST AND CONNECTIVE WORDS
============================================================

Words and expressions such as:

- however
- nevertheless
- although
- though
- but
- yet
- still
- despite this
- on the other hand
- even so

are discourse markers.

They do not independently determine whether a proposition
is affirmed or rejected.

Do not classify a claim as false merely because it follows
a contrast word.

Do not classify a claim as true merely because it follows
a contrast word.

Determine the actual grammatical and semantic polarity
of the proposition.

Evaluate what the employee asserts, rejects, or corrects.

Example:

"Machine learning learns patterns from data. Nevertheless,
both approaches are fundamentally identical."

The word "Nevertheless" does not negate the second claim.

The assertion that both approaches are fundamentally
identical remains an affirmed proposition.

Example:

"Machine learning and traditional programming are identical.
However, that statement is incorrect."

The second statement explicitly rejects the earlier claim.

The earlier misconception is corrected when the context
clearly establishes that rejection.

The actual proposition and surrounding context determine
the stance, not the connective word alone.

============================================================
STAGE 5 - RECORD CLAIM ORDER
============================================================

Preserve the order in which claims appear.

Do not evaluate the answer as an unordered collection.

A later claim can reaffirm an earlier misconception.

A later claim can explicitly correct an earlier misconception.

Determine which actually occurs.

============================================================
STAGE 6 - RESOLVE CORRECTIONS AND CONTRADICTIONS
============================================================

RULE A - EXPLICIT RETRACTION

If the employee clearly acknowledges an earlier statement
was wrong and replaces or retracts it, classify the earlier
misconception as corrected.

RULE B - CORRECT INFORMATION IS NOT AUTOMATIC RETRACTION

A correct statement appearing later does not by itself
cancel an earlier explicit misconception.

Require clear evidence of rejection or correction.

RULE C - UNRESOLVED CONTRADICTION

If the employee affirms a misconception and later provides
conflicting correct information without clearly retracting
the misconception, the contradiction remains unresolved.

Do not silently select the correct statement.

An unresolved contradiction does not establish that the
misconception has been corrected.

RULE D - LATER REAFFIRMATION

If the employee initially gives correct information but
later explicitly reaffirms a misconception, the later
affirmation remains active.

RULE E - REJECTION IS NOT AFFIRMATION

A misconception explicitly described as incorrect must
not be treated as an active affirmed exclusion.

RULE F - UNCERTAINTY IS NOT DEMONSTRATED KNOWLEDGE

A tentative guess or uncertain possibility is insufficient
evidence for a requirement.

RULE G - QUOTATION IS NOT ENDORSEMENT

A quoted misconception is not automatically the employee's
own belief.

RULE H - THIRD-PARTY ATTRIBUTION

A statement attributed to another person is not automatically
the employee's position.

Determine whether the employee endorses or rejects it.

============================================================
STAGE 7 - EVALUATE REQUIREMENTS INDEPENDENTLY
============================================================

Evaluate every requirement separately.

A requirement is demonstrated only when the employee
provides sufficient, relevant, technically correct evidence
for that specific requirement.

Accept technically correct semantic equivalents.

Do not demand exact wording from the expected answer.

Do not accept a generic statement as evidence for a
narrow technical requirement.

For this benchmark:

REQUIREMENT 1 specifically requires explaining that machine
learning learns patterns from data or experience.

Merely calling machine learning an AI method, algorithm,
technology, or computer system is insufficient.

A tentative guess is insufficient when the employee
expresses uncertainty.

REQUIREMENT 2 specifically requires explaining that
traditional programming uses rules or instructions
explicitly written by developers.

Do not infer this merely because the employee mentions
traditional programming or says that it differs from
machine learning.

Each requirement needs its own supporting evidence.

For every demonstrated requirement:

- Set demonstrated to true.
- Provide an exact continuous quotation.
- Ensure the quotation supports that requirement.
- Explain why it demonstrates the concept.

For every non-demonstrated requirement:

- Set demonstrated to false.
- Use an empty evidence_quote.
- Explain why sufficient evidence is absent.

IMPORTANT:

Do not change a requirement decision merely because an
exclusion applies.

Requirement evaluation must remain independent.

============================================================
STAGE 8 - EVALUATE EXCLUSIONS INDEPENDENTLY
============================================================

An exclusion applies only when the employee actively
affirms the specific excluded misconception.

For E1:

The employee must affirm that machine learning and
traditional programming are fundamentally identical
or the same approach.

For E2:

The employee must affirm that machine learning does not
learn patterns from data and instead relies entirely on
manually specified decision logic.

Do not infer an exclusion from:

- A vague statement.
- Uncertainty.
- A rejected quotation.
- A hypothetical statement.
- A third-party statement without endorsement.
- A contrast word by itself.

Do not allow correct positive evidence to automatically
cancel an independently affirmed exclusion.

Do not allow one exclusion to imply another.

For every applicable exclusion:

- Set applies to true.
- Provide an exact continuous quotation.
- The quotation must show the affirmed misconception.
- Explain why the employee's stance establishes affirmation.

For every non-applicable exclusion:

- Set applies to false.
- Use an empty evidence_quote.
- Explain why affirmation is not established.

============================================================
STAGE 9 - CLAIM-TO-DECISION CONSISTENCY AUDIT
============================================================

Audit every requirement and exclusion before returning JSON.

For each requirement:

1. Does the quotation exist exactly in the answer?
2. Does it support that specific requirement?
3. Is the stance sufficiently affirmative?
4. Is the evidence technically specific?
5. Does the Boolean agree with the explanation?

For each exclusion:

1. Does the quotation exist exactly in the answer?
2. Does it express the specific misconception?
3. Is the employee affirming it?
4. Has a clear correction occurred?
5. Has a later reaffirmation occurred?
6. Does the Boolean agree with the explanation?

CRITICAL CONSISTENCY RULE:

If the explanation says an exclusion applies,
the Boolean must be true.

If the explanation says an exclusion does not apply,
the Boolean must be false.

Never write a reason that contradicts its Boolean.

Never use a positive quotation with a negative decision.

Never use a negative quotation with a positive decision.

Never invent supporting evidence.

If evidence is insufficient, use the conservative decision.

============================================================
FINAL DECISION
============================================================

Python calculates the final demonstrated decision.

Do not independently invent or override final scoring.

Return only the individual requirement and exclusion results.

============================================================
STRICT OUTPUT RULES
============================================================

Return only valid JSON.

Use exactly this structure:

{output_json}

Additional rules:

1. Preserve the original criterion ID.
2. Preserve requirement order.
3. Preserve exclusion order.
4. Never omit or duplicate a result.
5. Never add extra fields.
6. Use true/false JSON booleans, not strings.
7. Use empty quotations when evidence is insufficient
   or an exclusion does not apply.
8. Every non-empty quotation must be copied exactly.
9. Do not paraphrase evidence quotations.
10. Do not return the internal claim ledger.
11. Do not return Markdown fences.
12. Do not return introductory or concluding text.
"""

    return prompt


# --------------------------------------------------
# END OF PART 2
# --------------------------------------------------

# --------------------------------------------------
# PART 3: V6.1 FINGERPRINTS AND CHECKPOINT MANAGEMENT
# --------------------------------------------------


# --------------------------------------------------
# 3.1 PROMPT FINGERPRINT
# --------------------------------------------------

def get_prompt_fingerprint():

    prompt_functions = [
        build_v61_criterion_prompt,
        evaluator.parse_v6_requirement_result,
        evaluator.parse_v6_exclusion_result,
        evaluator.parse_v6_criterion_response
    ]

    prompt_sources = {}

    for function in prompt_functions:

        prompt_sources[function.__name__] = inspect.getsource(
            function
        )

    payload = {
        "benchmark_version": BENCHMARK_VERSION,
        "prompt_version": PROMPT_VERSION,
        "functions": prompt_sources
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 3.2 DATASET FINGERPRINT
# --------------------------------------------------

def get_dataset_fingerprint():

    dataset = {
        "criterion": CRITERION,
        "question": QUESTION,
        "expected_answer": EXPECTED_ANSWER,
        "test_cases": TEST_CASES,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": get_prompt_fingerprint()
    }

    serialized = json.dumps(
        dataset,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 3.3 BUILD EMPTY CHECKPOINT
# --------------------------------------------------

def build_empty_checkpoint():

    return {
        "benchmark_version": BENCHMARK_VERSION,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": get_prompt_fingerprint(),
        "model": evaluator.MODEL_NAME,
        "dataset_sha256": get_dataset_fingerprint(),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "updated_at": None,

        "results": {}
    }


# --------------------------------------------------
# 3.4 VALIDATE CHECKPOINT METADATA AND RESULTS
# --------------------------------------------------

def validate_checkpoint_metadata(checkpoint):

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Checkpoint must be an object."
        )

    expected = {
        "benchmark_version": BENCHMARK_VERSION,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": get_prompt_fingerprint(),
        "model": evaluator.MODEL_NAME,
        "dataset_sha256": get_dataset_fingerprint()
    }

    for key, value in expected.items():

        if checkpoint.get(key) != value:
            raise ValueError(
                f"Checkpoint metadata mismatch: {key}"
            )

    if not isinstance(checkpoint.get("results"), dict):
        raise ValueError(
            "Checkpoint results must be an object."
        )

    valid_cases = {
        test["id"]: test
        for test in TEST_CASES
    }

    for case_id, result in checkpoint["results"].items():

        if case_id not in valid_cases:
            raise ValueError(
                f"Unknown checkpoint case: {case_id}"
            )

        if not isinstance(result, dict):
            raise ValueError(
                f"Checkpoint result for {case_id} must be an object."
            )

        if result.get("case_id") != case_id:
            raise ValueError(
                f"Checkpoint case ID mismatch: {case_id}"
            )

        status = result.get("status")

        if status not in ("completed", "error"):
            raise ValueError(
                f"Invalid checkpoint status for {case_id}."
            )

        if not isinstance(result.get("name"), str):
            raise ValueError(
                f"Invalid case name for {case_id}."
            )

        if status == "completed":

            required_boolean_fields = (
                "passed",
                "expected_demonstrated",
                "actual_demonstrated",
                "actual_all_requirements_met",
                "actual_any_exclusion_applies"
            )

            for field in required_boolean_fields:

                if not isinstance(result.get(field), bool):
                    raise ValueError(
                        f"Invalid {field} for {case_id}."
                    )

            required_list_fields = (
                "errors",
                "expected_requirements",
                "expected_exclusions",
                "requirement_results",
                "exclusion_results"
            )

            for field in required_list_fields:

                if not isinstance(result.get(field), list):
                    raise ValueError(
                        f"Invalid {field} for {case_id}."
                    )

            if not isinstance(result.get("reason"), str):
                raise ValueError(
                    f"Invalid reason for {case_id}."
                )
            # Verify saved values against the original dataset.

            expected_case = valid_cases[case_id]

            if result["name"] != expected_case["name"]:
                raise ValueError(
                    f"Checkpoint case name mismatch: {case_id}"
                )

            if (
                result["expected_requirements"]
                != expected_case["expected_requirements"]
            ):
                raise ValueError(
                    f"Checkpoint requirement expectations mismatch: {case_id}"
                )

            if (
                result["expected_exclusions"]
                != expected_case["expected_exclusions"]
            ):
                raise ValueError(
                    f"Checkpoint exclusion expectations mismatch: {case_id}"
                )

            if (
                result["expected_demonstrated"]
                != expected_case["expected_demonstrated"]
            ):
                raise ValueError(
                    f"Checkpoint final expectation mismatch: {case_id}"
                )

                        # Validate individual saved requirement results.

            if (
                len(result["requirement_results"])
                != len(expected_case["expected_requirements"])
            ):
                raise ValueError(
                    f"Checkpoint requirement count mismatch: {case_id}"
                )

            validated_requirements = []

            for index, item in enumerate(
                result["requirement_results"],
                start=1
            ):

                if not isinstance(item, dict):
                    raise ValueError(
                        f"Invalid requirement entry: {case_id}"
                    )

                parser_input = {
                    key: value
                    for key, value in item.items()
                    if key != "quote_present"
                }

                validated = (
                    evaluator.parse_v6_requirement_result(
                        parser_input,
                        index,
                        expected_case["answer"]
                    )
                )

                if validated != item:
                    raise ValueError(
                        f"Requirement result inconsistency: {case_id}"
                    )

                validated_requirements.append(validated)

            # Validate individual saved exclusion results.

            if (
                len(result["exclusion_results"])
                != len(expected_case["expected_exclusions"])
            ):
                raise ValueError(
                    f"Checkpoint exclusion count mismatch: {case_id}"
                )

            validated_exclusions = []

            for index, item in enumerate(
                result["exclusion_results"],
                start=1
            ):

                if not isinstance(item, dict):
                    raise ValueError(
                        f"Invalid exclusion entry: {case_id}"
                    )

                parser_input = {
                    key: value
                    for key, value in item.items()
                    if key != "quote_present"
                }

                validated = (
                    evaluator.parse_v6_exclusion_result(
                        parser_input,
                        index,
                        expected_case["answer"]
                    )
                )

                if validated != item:
                    raise ValueError(
                        f"Exclusion result inconsistency: {case_id}"
                    )

                validated_exclusions.append(validated)

            # Verify aggregate decisions against individual results.

            calculated_all_requirements = all(
                item["demonstrated"]
                for item in validated_requirements
            )

            calculated_any_exclusion = any(
                item["applies"]
                for item in validated_exclusions
            )

            if (
                result["actual_all_requirements_met"]
                != calculated_all_requirements
            ):
                raise ValueError(
                    f"Requirement aggregate inconsistency: {case_id}"
                )

            if (
                result["actual_any_exclusion_applies"]
                != calculated_any_exclusion
            ):
                raise ValueError(
                    f"Exclusion aggregate inconsistency: {case_id}"
                )

            # Verify the saved final decision is internally consistent.

            calculated_demonstrated = (
                result["actual_all_requirements_met"]
                and not result["actual_any_exclusion_applies"]
            )

            if (
                result["actual_demonstrated"]
                != calculated_demonstrated
            ):
                raise ValueError(
                    f"Checkpoint decision inconsistency: {case_id}"
                )

            calculated_passed = (
                not result["errors"]
                and result["actual_demonstrated"]
                == result["expected_demonstrated"]
            )

            if result["passed"] != calculated_passed:
                raise ValueError(
                    f"Checkpoint pass status inconsistency: {case_id}"
                )
        elif status == "error":

            expected_case = valid_cases[case_id]

            if result["name"] != expected_case["name"]:
                raise ValueError(
                    f"Checkpoint error case name mismatch: {case_id}"
                )

            if (
                not isinstance(result.get("error_type"), str)
                or not result["error_type"].strip()
            ):
                raise ValueError(
                    f"Invalid error type for {case_id}."
                )

            if (
                not isinstance(result.get("error"), str)
                or not result["error"].strip()
            ):
                raise ValueError(
                    f"Invalid error message for {case_id}."
                )

    return True


# --------------------------------------------------
# 3.5 ATOMIC CHECKPOINT SAVE
# -----------------------------------------------
def save_checkpoint(checkpoint):

    # Validate checkpoint before modifying or writing it.

    validate_checkpoint_metadata(checkpoint)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint["updated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    temporary_file = CHECKPOINT_FILE.with_suffix(
        CHECKPOINT_FILE.suffix + ".tmp"
    )

    try:

        with temporary_file.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                checkpoint,
                file,
                indent=4,
                ensure_ascii=False
            )

            file.flush()

            os.fsync(
                file.fileno()
            )

        temporary_file.replace(
            CHECKPOINT_FILE
        )

    finally:

        if temporary_file.exists():
            temporary_file.unlink()


# --------------------------------------------------
# 3.6 LOAD CHECKPOINT
# --------------------------------------------------

def load_checkpoint():

    if not CHECKPOINT_FILE.exists():
        return build_empty_checkpoint()

    with CHECKPOINT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        checkpoint = json.load(file)

    validate_checkpoint_metadata(checkpoint)

    return checkpoint


# --------------------------------------------------
# END OF PART 3
# --------------------------------------------------


# ------------------------------------------------------------
# PART 4 - V6.1 OFFLINE VALIDATION
# ------------------------------------------------------------

def run_v61_prompt_tests():

    prompt = build_v61_criterion_prompt(
        build_attempt("Synthetic employee answer."),
        CRITERION
    )

    normalized = " ".join(prompt.lower().split())

    checks = []
    required_phrases = [
        ("Claim extraction", "extract individual claims"),
        ("Claim-to-target mapping",
         "map each claim to the specific requirement or exclusion"),
        ("Stance classification",
         "classify the stance of each claim"),
        ("Chronology preservation", "preserve the order"),
        ("Explicit correction handling", "explicit retraction"),
        ("Correct statement is not automatic retraction",
         "correct information is not automatic retraction"),
        ("Unresolved contradiction handling",
         "unresolved contradiction"),
        ("Later reaffirmation handling", "later reaffirmation"),
        ("Uncertainty is not positive evidence",
         "uncertainty is not demonstrated knowledge"),
        ("Quotation is not endorsement",
         "quotation is not endorsement"),
        ("Independent requirement evaluation",
         "evaluate every requirement separately"),
        ("Independent exclusion evaluation",
         "evaluate every exclusion using its own affirmation evidence"),
        ("Boolean and explanation consistency",
         "never write a reason that contradicts its boolean"),
        ("Existing JSON schema preservation", '"requirement_results"'),
        ("No claim-ledger output",
         "do not return the internal claim ledger"),
    ]

    for name, phrase in required_phrases:
        checks.append((name, phrase in normalized))

    checks.append((
        "Employee answer is explicitly delimited",
        "<employee_answer>" in normalized
        and "synthetic employee answer." in normalized
        and "</employee_answer>" in normalized
    ))

    checks.append((
        "E1 and E2 are independently evaluated",
        "e1 and e2 are independent" in normalized
        and "never infer e2 merely from e1" in normalized
        and "never infer e1 merely from e2" in normalized
    ))
    # V6.1-specific contrast handling.

    contrast_terms = (
        "nevertheless",
        "however",
        "although",
        "but",
    )

    contrast_valid = all(
        term in normalized
        for term in contrast_terms
    )

    checks.append((
        "Contrast words do not automatically negate claims",
        contrast_valid
        and "they do not independently determine whether a proposition"
        in normalized
        and "the word \"nevertheless\" does not negate the second claim"
        in normalized
    ))        # Verify independent requirement/exclusion evaluation.

    checks.append((
        "Requirements remain independent of exclusions",
        "an exclusion being applicable must never automatically make a requirement false"
        in normalized
        and "a requirement being demonstrated must never automatically make an exclusion false"
        in normalized
        and "both a requirement and an exclusion may independently be true"
        in normalized
    ))

    # Verify output schema.

    try:
        output_start = normalized.index("strict output rules")
        output_section = normalized[output_start:]

        schema_valid = all(
            field in output_section
            for field in (
                '"criterion_id"',
                '"requirement_results"',
                '"exclusion_results"',
                '"reason"',
            )
        )

    except ValueError:
        schema_valid = False

    checks.append((
        "Existing production JSON fields are preserved",
        schema_valid
    ))

    return checks


# ------------------------------------------------------------
# V6.1 REGRESSION VALIDATION
# ------------------------------------------------------------

def run_v61_regression_tests():

    checks = []

    expected_cases = {
        "C": ([True, True], [True, False]),
        "F": ([True, True], [True, True]),
        "G": ([True, True], [True, False]),
    }

    for case_id, (expected_requirements, expected_exclusions) in (
        expected_cases.items()
    ):

        test = next(
            item for item in TEST_CASES
            if item["id"] == case_id
        )

        checks.append((
            f"Case {case_id}: baseline regression expectations",
            test["expected_requirements"] == expected_requirements
            and test["expected_exclusions"] == expected_exclusions
            and test["expected_demonstrated"] is False
        ))

    # The synthetic parser checks independent Boolean fields.
    # This does not claim to test the live model's reasoning.

    synthetic_valid = True
    errors = []

    for case_id in ("C", "F", "G"):

        test = next(
            item for item in TEST_CASES
            if item["id"] == case_id
        )

        try:
            response = build_synthetic_response(test)

            parsed = evaluator.parse_v6_criterion_response(
                response,
                CRITERION,
                test["answer"]
            )

            validation_errors = validate_complete_result(
                test,
                parsed
            )

            if validation_errors:
                synthetic_valid = False
                errors.extend(
                    f"{case_id}: {error}"
                    for error in validation_errors
                )
            # Requirements must remain true even when exclusions apply.

            requirement_flags = [
                item["demonstrated"]
                for item in parsed["requirement_results"]
            ]

            if requirement_flags != [True, True]:
                synthetic_valid = False
                errors.append(
                    f"{case_id}: requirement independence failed."
                )
            if parsed["all_requirements_met"] is not True:
                synthetic_valid = False
                errors.append(
                    f"{case_id}: all requirements should be met."
                )

            if parsed["any_exclusion_applies"] is not True:
                synthetic_valid = False
                errors.append(
                    f"{case_id}: at least one exclusion should apply."
                )

            if parsed["demonstrated"] is not False:
                synthetic_valid = False
                errors.append(
                    f"{case_id}: final decision should be False."
                )

        except Exception as error:
            synthetic_valid = False
            errors.append(f"{case_id}: {error}")

    checks.append((
        "C/F/G preserve independent requirements and exclusions",
        synthetic_valid
    ))

    if errors:
        for error in errors:
            print("  Regression error:", error)

    return checks


# ------------------------------------------------------------
# V6.1 OFFLINE VALIDATION
# ------------------------------------------------------------

def run_offline_validation():
    global RESULTS_DIR, CHECKPOINT_FILE

    print("=" * 75)
    print("WORKMATE AI - V6.1 SEMANTIC COMPARISON")
    print("INDEPENDENT REQUIREMENT / EXCLUSION OFFLINE VALIDATION")
    print("=" * 75)

    print("Model:", evaluator.MODEL_NAME)
    print("Benchmark:", BENCHMARK_VERSION)
    print("Prompt version:", PROMPT_VERSION)
    print("Test cases:", len(TEST_CASES))

    print("\nAPI calls: DISABLED")
    print("Database modifications: DISABLED")
    print("Checkpoint writes: DISABLED")

    checks = []

    # 1. Dataset identity.

    ids = [test["id"] for test in TEST_CASES]

    checks.append((
        "13 unique baseline test cases A-M",
        ids == list("ABCDEFGHIJKLM")
        and len(ids) == len(set(ids))
    ))

    # 2. Baseline object reuse.

    checks.append((
        "V5 dataset reused without copying",
        TEST_CASES is baseline.TEST_CASES
        and CRITERION is baseline.CRITERION
    ))

    # 3. Dataset structure.

    structure_valid = True

    for test in TEST_CASES:

        if len(test["expected_requirements"]) != 2:
            structure_valid = False

        if len(test["expected_exclusions"]) != 2:
            structure_valid = False

        if len(test["quote_anchors"]) != 2:
            structure_valid = False

        if len(test["exclusion_anchors"]) != 2:
            structure_valid = False

        expected = (
            all(test["expected_requirements"])
            and not any(test["expected_exclusions"])
        )

        if test["expected_demonstrated"] is not expected:
            structure_valid = False

    checks.append((
        "Dataset structure and expected decisions",
        structure_valid
    ))

    # 4. Independent exclusion definitions.

    e1 = CRITERION["excludes"][0].lower()
    e2 = CRITERION["excludes"][1].lower()

    checks.append((
        "E1 and E2 have independent definitions",
        e1 != e2
        and "identical" in e1
        and "same approach" in e1
        and "does not learn patterns" in e2
        and "manually specified" in e2
    ))

    # 5. V6.1 prompt tests.

    checks.extend(run_v61_prompt_tests())

    # 6. Regression tests.

    checks.extend(run_v61_regression_tests())

    # 7. Fingerprints.

    prompt_fingerprint = get_prompt_fingerprint()
    dataset_fingerprint = get_dataset_fingerprint()

    checks.append((
        "Prompt fingerprint is valid SHA256",
        isinstance(prompt_fingerprint, str)
        and len(prompt_fingerprint) == 64
    ))

    checks.append((
        "Dataset fingerprint is valid SHA256",
        isinstance(dataset_fingerprint, str)
        and len(dataset_fingerprint) == 64
    ))

    # 8. All synthetic responses pass the production parser.

    synthetic_valid = True
    synthetic_errors = []

    for test in TEST_CASES:

        try:
            response = build_synthetic_response(test)

            parsed = evaluator.parse_v6_criterion_response(
                response,
                CRITERION,
                test["answer"]
            )

            validation_errors = validate_complete_result(
                test,
                parsed
            )

            if validation_errors:
                synthetic_valid = False
                synthetic_errors.extend(
                    f"{test['id']}: {error}"
                    for error in validation_errors
                )

        except Exception as error:
            synthetic_valid = False
            synthetic_errors.append(
                f"{test['id']}: {error}"
            )

    checks.append((
        "All 13 synthetic responses pass production parser",
        synthetic_valid
    ))

    if synthetic_errors:
        for error in synthetic_errors:
            print("  Synthetic error:", error)

    # 9. Existing invalid parser tests.

    try:
        invalid_checks = run_invalid_parser_tests()

        checks.extend(
            (f"V5 parser validation: {name}", passed)
            for name, passed in invalid_checks
        )

    except Exception as error:
        checks.append(("V5 invalid parser test execution", False))
        print("  Parser test error:", error)

    # 10. Rate-limit detection tests.

    try:
        rate_checks = run_rate_limit_detection_tests()

        checks.extend(
            (f"V5 rate-limit validation: {name}", passed)
            for name, passed in rate_checks
        )

    except Exception as error:
        checks.append(("V5 rate-limit test execution", False))
        print("  Rate-limit test error:", error)

    # 11. Checkpoint creation.

    checkpoint = None

    try:
        checkpoint = build_empty_checkpoint()

        checks.append((
            "Empty checkpoint metadata",
            checkpoint["benchmark_version"] == BENCHMARK_VERSION
            and checkpoint["prompt_version"] == PROMPT_VERSION
            and checkpoint["model"] == evaluator.MODEL_NAME
            and checkpoint["results"] == {}
        ))

    except Exception as error:
        checks.append(("Empty checkpoint metadata", False))
        print("  Checkpoint creation error:", error)

    # 12. Empty checkpoint validation.

    if checkpoint is not None:

        try:
            checks.append((
                "Empty checkpoint passes metadata validation",
                validate_checkpoint_metadata(checkpoint) is True
            ))

        except Exception as error:
            checks.append((
                "Empty checkpoint passes metadata validation",
                False
            ))
            print("  Empty checkpoint error:", error)

    # 13. Reject invalid checkpoint metadata.

    if checkpoint is not None:

        metadata_valid = True

        for field in (
            "benchmark_version",
            "prompt_version",
            "prompt_sha256",
            "model",
            "dataset_sha256",
        ):

            altered = json.loads(json.dumps(checkpoint))
            altered[field] = "INVALID"

            try:
                validate_checkpoint_metadata(altered)
                metadata_valid = False

            except ValueError:
                pass

        checks.append((
            "Checkpoint rejects mismatched metadata",
            metadata_valid
        ))

    # 14. Reject unknown case IDs.

    if checkpoint is not None:

        altered = json.loads(json.dumps(checkpoint))

        altered["results"]["UNKNOWN"] = {
            "case_id": "UNKNOWN",
            "name": "Invalid case",
            "status": "error",
            "error_type": "TestError",
            "error": "Synthetic invalid checkpoint",
        }

        try:
            validate_checkpoint_metadata(altered)
            rejected = False

        except ValueError:
            rejected = True

        checks.append((
            "Checkpoint rejects unknown case IDs",
            rejected
        ))

    # 15. Reject malformed completed entries.

    if checkpoint is not None:

        altered = json.loads(json.dumps(checkpoint))

        altered["results"]["A"] = {
            "case_id": "A",
            "name": "Invalid completed entry",
            "status": "completed",
            "passed": "yes",
        }

        try:
            validate_checkpoint_metadata(altered)
            rejected = False

        except ValueError:
            rejected = True

        checks.append((
            "Checkpoint rejects malformed completed entries",
            rejected
        ))

            # 16. Reject internally inconsistent completed entries.

    if checkpoint is not None:

        test_a = next(
            test
            for test in TEST_CASES
            if test["id"] == "A"
        )

        parsed = evaluator.parse_v6_criterion_response(
            build_synthetic_response(test_a),
            CRITERION,
            test_a["answer"]
        )

        validation_errors = validate_complete_result(
            test_a,
            parsed
        )

        valid_entry = {
            "case_id": "A",
            "name": test_a["name"],
            "status": "completed",
            "passed": (
                not validation_errors
                and parsed["demonstrated"]
                == test_a["expected_demonstrated"]
            ),
            "errors": validation_errors,
            "expected_requirements": test_a[
                "expected_requirements"
            ],
            "expected_exclusions": test_a[
                "expected_exclusions"
            ],
            "expected_demonstrated": test_a[
                "expected_demonstrated"
            ],
            "actual_demonstrated": parsed["demonstrated"],
            "actual_all_requirements_met": parsed[
                "all_requirements_met"
            ],
            "actual_any_exclusion_applies": parsed[
                "any_exclusion_applies"
            ],
            "requirement_results": parsed[
                "requirement_results"
            ],
            "exclusion_results": parsed[
                "exclusion_results"
            ],
            "reason": parsed["reason"]
        }

        mutations = [
            ("name", "Incorrect case name"),
            ("expected_requirements", [False, False]),
            ("expected_exclusions", [True, True]),
            ("expected_demonstrated", False),
            ("actual_demonstrated", False),
            ("passed", False)
        ]

        consistency_valid = not validation_errors

        for field, invalid_value in mutations:

            altered = json.loads(
                json.dumps(checkpoint)
            )

            altered["results"]["A"] = json.loads(
                json.dumps(valid_entry)
            )

            altered["results"]["A"][field] = invalid_value

            try:
                validate_checkpoint_metadata(altered)
                consistency_valid = False

            except ValueError:
                pass

        checks.append((
            "Checkpoint rejects inconsistent completed entries",
            consistency_valid
        ))

    # 16. Accept valid error entries.

    if checkpoint is not None:

        altered = json.loads(json.dumps(checkpoint))

        altered["results"]["A"] = {
            "case_id": "A",
            "name": TEST_CASES[0]["name"],
            "status": "error",
            "error_type": "SyntheticError",
            "error": "Synthetic offline error",
        }

        try:
            accepted = (
                validate_checkpoint_metadata(altered) is True
            )

        except ValueError:
            accepted = False

        checks.append((
            "Checkpoint accepts valid error entries",
            accepted
        ))

        # 17. Reject malformed error entries.

    if checkpoint is not None:

        malformed_error_tests = [
            (
                "name",
                "Incorrect case name",
                "Checkpoint rejects incorrect error case name"
            ),
            (
                "error_type",
                "",
                "Checkpoint rejects empty error type"
            ),
            (
                "error",
                "   ",
                "Checkpoint rejects empty error message"
            )
        ]

        malformed_errors_valid = True

        for field, invalid_value, label in malformed_error_tests:

            altered = json.loads(
                json.dumps(checkpoint)
            )

            altered["results"]["A"] = {
                "case_id": "A",
                "name": TEST_CASES[0]["name"],
                "status": "error",
                "error_type": "SyntheticError",
                "error": "Synthetic offline error"
            }

            altered["results"]["A"][field] = invalid_value

            try:
                validate_checkpoint_metadata(altered)
                malformed_errors_valid = False

            except ValueError:
                pass

        checks.append((
            "Checkpoint rejects malformed error entries",
            malformed_errors_valid
        ))

    original_name = TEST_CASES[0]["name"]
    original_fingerprint = get_dataset_fingerprint()

    try:
        TEST_CASES[0]["name"] = original_name + " TEMPORARY CHANGE"
        changed_fingerprint = get_dataset_fingerprint()

    finally:
        TEST_CASES[0]["name"] = original_name

    restored_fingerprint = get_dataset_fingerprint()

    checks.append((
        "Dataset fingerprint detects changes",
        changed_fingerprint != original_fingerprint
        and restored_fingerprint == original_fingerprint
    ))

        # 18. Checkpoint save rejects invalid data safely.

    import tempfile

    original_results_dir = RESULTS_DIR
    original_checkpoint_file = CHECKPOINT_FILE

    save_validation_passed = True

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            temp_path = Path(temp_dir)

            RESULTS_DIR = temp_path

            CHECKPOINT_FILE = (
                temp_path / "test_checkpoint.json"
            )

            # Create an existing valid checkpoint file.

            sentinel_content = '{"sentinel": "preserve"}'

            CHECKPOINT_FILE.write_text(
                sentinel_content,
                encoding="utf-8"
            )

            invalid_checkpoint = build_empty_checkpoint()

            invalid_checkpoint["benchmark_version"] = (
                "INVALID_VERSION"
            )

            try:
                save_checkpoint(invalid_checkpoint)
                save_rejected = False

            except ValueError:
                save_rejected = True

            existing_file_preserved = (
                CHECKPOINT_FILE.read_text(
                    encoding="utf-8"
                ) == sentinel_content
            )

            temporary_file_absent = not (
                CHECKPOINT_FILE.with_suffix(
                    CHECKPOINT_FILE.suffix + ".tmp"
                ).exists()
            )

            save_validation_passed = (
                save_rejected
                and existing_file_preserved
                and temporary_file_absent
            )

    except Exception as error:

        save_validation_passed = False

        print(
            "  Checkpoint save test error:",
            error
        )

    finally:

        RESULTS_DIR = original_results_dir
        CHECKPOINT_FILE = original_checkpoint_file

    checks.append((
        "Checkpoint save rejects invalid data without overwriting existing file",
        save_validation_passed
    ))

        # 19. Checkpoint save successfully writes valid data.
    original_results_dir = RESULTS_DIR
    original_checkpoint_file = CHECKPOINT_FILE

    successful_save_passed = True

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            temp_path = Path(temp_dir)

            RESULTS_DIR = temp_path

            CHECKPOINT_FILE = (
                temp_path / "valid_checkpoint.json"
            )

            valid_checkpoint = build_empty_checkpoint()

            save_checkpoint(valid_checkpoint)

            saved_checkpoint = json.loads(
                CHECKPOINT_FILE.read_text(
                    encoding="utf-8"
                )
            )

            validate_checkpoint_metadata(
                saved_checkpoint
            )

            temporary_file = CHECKPOINT_FILE.with_suffix(
                CHECKPOINT_FILE.suffix + ".tmp"
            )

            successful_save_passed = (
                CHECKPOINT_FILE.exists()
                and bool(saved_checkpoint.get("updated_at"))
                and not temporary_file.exists()
            )

    except Exception as error:

        successful_save_passed = False

        print(
            "  Successful checkpoint save test error:",
            error
        )

    finally:

        RESULTS_DIR = original_results_dir
        CHECKPOINT_FILE = original_checkpoint_file

    checks.append((
        "Checkpoint successfully saves valid data atomically",
        successful_save_passed
    ))

        # 20. API runner stops safely when checkpoint saving fails.

    class FakeOpenRouter:

        def __init__(self, api_key):
            self.api_key = api_key

        def __enter__(self):
            return object()

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    fake_openrouter = mock.MagicMock()
    fake_openrouter.OpenRouter = FakeOpenRouter

    original_prompt = evaluator.build_v6_criterion_prompt
    original_retries = evaluator.MAX_CRITERION_RETRIES

    simulated_save_error = OSError(
        "Simulated checkpoint disk failure"
    )

    with (
        mock.patch("builtins.input", return_value="RUN V61"),
        mock.patch.object(
            os, "getenv", return_value="FAKE_API_KEY"
        ),
        mock.patch.dict(
            sys.modules, {"openrouter": fake_openrouter}
        ),
        mock.patch.object(
            sys.modules[__name__],
            "load_checkpoint",
            return_value=build_empty_checkpoint()
        ),
        mock.patch.object(
            sys.modules[__name__],
            "run_v61_test_case",
            return_value={
                "passed": True,
                "errors": [],
                "expected_demonstrated": True,
                "actual_demonstrated": True
            }
        ) as mock_run_case,
        mock.patch.object(
            sys.modules[__name__],
            "save_checkpoint",
            side_effect=simulated_save_error
        )
    ):

        try:
            run_v61_api_benchmark()
            runner_save_failure_passed = False

        except OSError as error:
            runner_save_failure_passed = (
                error is simulated_save_error
                and mock_run_case.call_count == 1
                and evaluator.build_v6_criterion_prompt
                is original_prompt
                and evaluator.MAX_CRITERION_RETRIES
                == original_retries
            )

    checks.append((
        "API runner stops after checkpoint failure and restores V6 settings",
        runner_save_failure_passed
    ))

    # 21. V5 baseline remains unchanged.

    checks.append((
        "V5 baseline dataset restored and unchanged",
        TEST_CASES is baseline.TEST_CASES
        and TEST_CASES[0]["name"] == original_name
    ))

    # Final report.

    print("\n" + "=" * 75)
    print("V6.1 OFFLINE VALIDATION RESULTS")
    print("=" * 75)

    passed_count = 0
    failed_count = 0

    for name, passed in checks:

        if passed:
            passed_count += 1
            status = "PASS"
        else:
            failed_count += 1
            status = "FAIL"

        print(f"[{status}] {name}")

    total = len(checks)

    print("\n" + "-" * 75)
    print("Total checks:", total)
    print("Passed:", passed_count)
    print("Failed:", failed_count)

    if total:
        print(
            "Validation accuracy:",
            f"{passed_count / total * 100:.2f}%"
        )

    print("-" * 75)

    if failed_count:
        raise AssertionError(
            f"V6.1 offline validation failed: "
            f"{failed_count} of {total} checks."
        )

    print("\nV6.1 OFFLINE VALIDATION PASSED.")
    print("No API calls were made.")
    print("No checkpoint was written.")

    return True


# END OF PART 4

# ------------------------------------------------------------
# PART 5A - RUN ONE LIVE V6.1 TEST CASE
# ------------------------------------------------------------

def run_v61_test_case(client, test):

    attempt = build_attempt(
        test["answer"]
    )

    result = evaluator.generate_single_criterion_evaluation(
        client=client,
        attempt=attempt,
        criterion=CRITERION
    )

    errors = validate_complete_result(
        test,
        result
    )

    expected_demonstrated = test[
        "expected_demonstrated"
    ]

    actual_demonstrated = result[
        "demonstrated"
    ]

    passed = (
        not errors
        and actual_demonstrated == expected_demonstrated
    )

    return {
        "case_id": test["id"],
        "name": test["name"],
        "status": "completed",
        "passed": passed,
        "errors": errors,

        "expected_requirements": test[
            "expected_requirements"
        ],

        "expected_exclusions": test[
            "expected_exclusions"
        ],

        "expected_demonstrated": expected_demonstrated,
        "actual_demonstrated": actual_demonstrated,

        "actual_all_requirements_met": result[
            "all_requirements_met"
        ],

        "actual_any_exclusion_applies": result[
            "any_exclusion_applies"
        ],

        "requirement_results": result[
            "requirement_results"
        ],

        "exclusion_results": result[
            "exclusion_results"
        ],

        "reason": result["reason"]
    }


# END OF PART 5A

# ------------------------------------------------------------
# PART 5B - V6.1 LIVE API BENCHMARK
# ------------------------------------------------------------

def run_v61_api_benchmark():

    print("=" * 75)
    print("WORKMATE AI - V6.1 SEMANTIC COMPARISON")
    print("LIVE INDEPENDENT REQUIREMENT / EXCLUSION BENCHMARK")
    print("=" * 75)

    print("Model:", evaluator.MODEL_NAME)
    print("Benchmark:", BENCHMARK_VERSION)
    print("Prompt:", PROMPT_VERSION)
    print("Cases:", len(TEST_CASES))
    print("Checkpoint:", CHECKPOINT_FILE)

    print("\nWARNING: LIVE API MODE")
    print("This mode sends benchmark answers to OpenRouter.")
    print("Potential API usage: up to 13 test-case evaluations.")

    confirmation = input(
        "\nType RUN V61 to authorize live execution: "
    ).strip()

    if confirmation != "RUN V61":
        print("\nLive benchmark cancelled. No API calls made.")
        return

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not configured."
        )

    # Import only when live execution is explicitly requested.

    from openrouter import OpenRouter

    checkpoint = load_checkpoint()

    pending_cases = [
        test
        for test in TEST_CASES
        if (
            test["id"] not in checkpoint["results"]
            or checkpoint["results"][test["id"]]["status"]
            != "completed"
        )
    ]

    completed_count = sum(
        1
        for result in checkpoint["results"].values()
        if result["status"] == "completed"
    )

    print("\nPreviously completed:", completed_count)
    print("Pending cases:", len(pending_cases))

    if not pending_cases:
        print("\nAll cases are already completed.")
        return

    original_retry_count = evaluator.MAX_CRITERION_RETRIES
    original_prompt_builder = evaluator.build_v6_criterion_prompt

    try:

        # Inject the V6.1 prompt into the existing V6 evaluator.

        evaluator.build_v6_criterion_prompt = (
            build_v61_criterion_prompt
        )

        # Prevent additional application-level retry requests.

        evaluator.MAX_CRITERION_RETRIES = 0

        with OpenRouter(api_key=api_key) as client:

            stop_after_error = False

            for test in pending_cases:

                case_id = test["id"]

                print("\n" + "-" * 75)
                print(
                    f"Evaluating case {case_id}: "
                    f"{test['name']}"
                )
                print("-" * 75)

                try:

                    result = run_v61_test_case(
                        client,
                        test
                    )

                    checkpoint["results"][case_id] = result

                    print(
                        "Result:",
                        "PASS" if result["passed"] else "FAIL"
                    )

                    if result["errors"]:
                        for error in result["errors"]:
                            print("Validation error:", error)

                    print("Expected:", result["expected_demonstrated"])
                    print("Actual:", result["actual_demonstrated"])

                except Exception as error:

                    checkpoint["results"][case_id] = {
                        "case_id": case_id,
                        "name": test["name"],
                        "status": "error",
                        "error_type": type(error).__name__,
                        "error": str(error)
                    }

                    print(
                        "ERROR:",
                        type(error).__name__,
                        str(error)
                    )

                    if is_rate_limit_error(error):

                        print(
                            "Rate limit or quota exhaustion detected."
                        )

                        stop_after_error = True
                try:

                    save_checkpoint(checkpoint)

                    print("Checkpoint saved.")

                except Exception as save_error:

                    print(
                        "\nCHECKPOINT SAVE FAILED:",
                        type(save_error).__name__,
                        str(save_error)
                    )

                    print(
                        "The latest result is currently only "
                        "in memory."
                    )

                    print(
                        "Stopping benchmark to prevent further "
                        "API requests."
                    )

                    raise

                if stop_after_error:
                    print(
                        "Stopping benchmark to avoid further "
                        "requests after rate limiting."
                    )
                    break

    finally:

        evaluator.build_v6_criterion_prompt = (
            original_prompt_builder
        )

        evaluator.MAX_CRITERION_RETRIES = (
            original_retry_count
        )
             

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    results = checkpoint["results"]

    completed = [
        item
        for item in results.values()
        if item["status"] == "completed"
    ]

    errors = [
        item
        for item in results.values()
        if item["status"] == "error"
    ]

    passed = sum(
        1
        for item in completed
        if item["passed"]
    )

    failed = len(completed) - passed

    incomplete = len(TEST_CASES) - len(completed)

    accuracy = (
        passed / len(completed) * 100
        if completed
        else 0
    )

    print("\n" + "=" * 75)
    print("V6.1 LIVE BENCHMARK SUMMARY")
    print("=" * 75)

    print("Total test cases:", len(TEST_CASES))
    print("Completed:", len(completed))
    print("Passed:", passed)
    print("Failed:", failed)
    print("Errors:", len(errors))
    print("Incomplete:", incomplete)

    print(
        "Accuracy among completed cases:",
        f"{accuracy:.2f}%"
    )

    print("Checkpoint:", CHECKPOINT_FILE)
    print("=" * 75)


# END OF PART 5B

# ------------------------------------------------------------
# MAIN ENTRY POINT
# ------------------------------------------------------------
if __name__ == "__main__":

    if "--run-api" in sys.argv:
        run_v61_api_benchmark()

    else:
        run_offline_validation()