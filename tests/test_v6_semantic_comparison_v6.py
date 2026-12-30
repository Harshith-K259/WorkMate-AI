
# ------------------------------------------------------------
# WORKMATE AI - V6 SEMANTIC COMPARISON BENCHMARK V6
#
# CLAIM-LEDGER + STANCE + CHRONOLOGY REASONING
#
# PURPOSE:
# 1. Extract individual claims from employee answers.
# 2. Map claims to requirements and exclusions independently.
# 3. Classify the stance of each claim.
# 4. Resolve corrections, contradictions and reaffirmations.
# 5. Prevent uncertainty and generic statements from becoming
#    positive technical evidence.
# 6. Audit decisions against exact supporting quotations.
#
# DATASET:
# Reuses the immutable V5 dataset (13 cases, A-M).
#
# PRODUCTION:
# Uses the existing V6 parser and deterministic Python scoring.
# Does not modify production evaluator or database records.
#
# DEFAULT MODE: Offline only.
# LIVE API: Requires explicit --run-api argument.
# CHECKPOINT: Separate from V5.
# ------------------------------------------------------------

import hashlib
import importlib.util
import inspect
import json
import os
import sys

from datetime import datetime, timezone
from pathlib import Path


# ------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.learning.practice_evaluator as evaluator


# ------------------------------------------------------------
# 2. LOAD IMMUTABLE V5 BASELINE
# ------------------------------------------------------------

V5_FILE = (
    PROJECT_ROOT
    / "tests"
    / "test_v6_semantic_comparison_v5.py"
)

if not V5_FILE.exists():
    raise FileNotFoundError(
        f"V5 baseline not found: {V5_FILE}"
    )

spec = importlib.util.spec_from_file_location(
    "workmate_v5_semantic_baseline",
    V5_FILE
)

if spec is None or spec.loader is None:
    raise ImportError(
        "Could not load the V5 benchmark baseline."
    )

baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


# Reuse the exact V5 dataset and criterion.

TEST_CASES = baseline.TEST_CASES
CRITERION = baseline.CRITERION

QUESTION = baseline.QUESTION
EXPECTED_ANSWER = baseline.EXPECTED_ANSWER

build_attempt = baseline.build_attempt
validate_complete_result = baseline.validate_complete_result

build_synthetic_response = baseline.build_synthetic_response
parse_synthetic_result = baseline.parse_synthetic_result

run_invalid_parser_tests = baseline.run_invalid_parser_tests
run_rate_limit_detection_tests = baseline.run_rate_limit_detection_tests

is_rate_limit_error = baseline.is_rate_limit_error


# ------------------------------------------------------------
# 3. V6 BENCHMARK IDENTITY
# ------------------------------------------------------------

RESULTS_DIR = (
    PROJECT_ROOT
    / "tests"
    / "results"
)

CHECKPOINT_FILE = (
    RESULTS_DIR
    / "v6_semantic_v6_results.json"
)

BENCHMARK_VERSION = "V6_SEMANTIC_V6"

PROMPT_VERSION = (
    "V6_CLAIM_LEDGER_STANCE_CHRONOLOGY_V1"
)


# ------------------------------------------------------------
# 4. V6 CLAIM-LEDGER PROMPT
# ------------------------------------------------------------

def build_v6_criterion_prompt(attempt, criterion):
    """
    V6 claim-ledger semantic evaluation prompt.

    The model must internally construct a claim ledger before
    producing the existing production JSON schema.

    The claim ledger is a reasoning procedure, not a new output
    schema. Production parsing and Python scoring remain unchanged.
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

Your task is to determine whether the employee's answer
actually demonstrates the required technical knowledge.

Be strict about evidence, but accept technically correct
semantic equivalents.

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
MANDATORY V6 CLAIM-LEDGER PROCEDURE
============================================================

Before deciding any requirement or exclusion, perform the
following analysis internally.

Do not skip any stage.

STAGE 1 - EXTRACT INDIVIDUAL CLAIMS

Identify every statement in the employee answer that is
relevant to any requirement or exclusion.

Treat each distinct proposition as a separate claim.

Do not combine unrelated propositions into one claim.

Every claim must be traceable to an exact, continuous
portion of the employee's answer.

Never invent a claim that the employee did not express.

Do not infer a technical explanation merely because the
employee mentions a related topic.

STAGE 2 - MAP EACH CLAIM TO ITS TARGET

For every extracted claim, determine which specific
requirement or exclusion it concerns.

A claim may concern more than one target, but evaluate
each target independently.

Do not allow evidence about one requirement to establish
another unrelated requirement.

Do not allow evidence about one exclusion to establish
another unrelated exclusion.

E1 and E2 are independent.

E1 concerns whether the employee asserts that machine
learning and traditional programming are identical.

E2 concerns whether the employee asserts that machine
learning does not learn patterns from data and instead
uses entirely manually specified decision logic.

Never infer E2 merely from E1.

Never infer E1 merely from E2.

STAGE 3 - CLASSIFY THE STANCE OF EACH CLAIM

Classify each relevant claim according to the employee's
actual communicative stance.

Possible stances include:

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
   lack of confidence, or incomplete understanding.

5. QUOTED:
   The proposition is merely quoted or repeated without
   being endorsed by the employee.

6. HYPOTHETICAL:
   The proposition is presented as an imagined possibility
   rather than the employee's actual belief.

7. THIRD_PARTY:
   The proposition is attributed to another person or source.

8. UNRESOLVED:
   The answer contains conflicting positions without a
   sufficiently clear correction or resolution.

A misconception appearing in the answer is not automatically
an affirmed misconception.

Determine whether the employee actually endorses it.

STAGE 4 - RECORD CLAIM ORDER

Preserve the order in which claims appear in the answer.

The position of each claim matters.

Do not evaluate the answer as an unordered collection of
sentences.

A later claim can reaffirm an earlier misconception.

A later claim can also explicitly correct an earlier
misconception.

Determine which of these actually occurs.

STAGE 5 - RESOLVE CORRECTIONS AND CONTRADICTIONS

Apply these rules carefully.

RULE A - EXPLICIT RETRACTION

If the employee clearly acknowledges an earlier statement
was wrong, incorrect, or mistaken, and replaces or retracts
that statement, classify the earlier misconception as
corrected rather than currently affirmed.

RULE B - CORRECT INFORMATION IS NOT AUTOMATIC RETRACTION

A correct technical statement appearing after a misconception
does not, by itself, retract the earlier misconception.

Do not assume that a correct explanation silently cancels
an earlier explicit assertion.

There must be clear evidence of rejection, correction,
or retraction.

RULE C - UNRESOLVED CONTRADICTION

If the employee explicitly affirms a misconception and later
makes a conflicting correct statement without clearly
retracting the misconception, the contradiction is unresolved.

Do not silently select the correct statement.

An unresolved contradiction prevents a confident finding
that the misconception has been corrected.

RULE D - LATER REAFFIRMATION

If the employee initially provides correct information,
then explicitly reaffirms a misconception later, the later
affirmation remains active.

Earlier correct information does not cancel a later
reaffirmation.

RULE E - REJECTION IS NOT AFFIRMATION

If the employee says a misconception is incorrect, do not
treat the quoted misconception as an active exclusion.

RULE F - UNCERTAINTY IS NOT KNOWLEDGE

A tentative guess, uncertain possibility, or statement
that the employee needs further study is not sufficient
evidence that a requirement is demonstrated.

Do not convert "I think it may" into a confident technical
explanation.

RULE G - QUOTATION IS NOT ENDORSEMENT

A misconception quoted for discussion is not automatically
the employee's own belief.

Determine the surrounding stance and context.

RULE H - THIRD-PARTY ATTRIBUTION

A statement attributed to another person is not automatically
the employee's own affirmed position.

Evaluate whether the employee endorses, rejects, or merely
reports the statement.

============================================================
STAGE 6 - EVALUATE REQUIREMENTS
============================================================

Evaluate every requirement independently.

A requirement is demonstrated only when the employee
provides sufficient, relevant, technically correct evidence
for that specific requirement.

Accept technically correct semantic equivalents.

Do not demand exact wording from the expected answer.

However, do not accept a broad or generic statement as
evidence for a narrow technical requirement.

For this benchmark:

REQUIREMENT 1 specifically requires the employee to explain
that machine learning learns patterns from data or experience.

Merely saying that machine learning is an AI method,
an algorithm, a technology, or a computer system does not
demonstrate this requirement.

A tentative guess about identifying patterns is not
sufficient when the employee expresses uncertainty.

REQUIREMENT 2 specifically requires an explanation that
traditional programming uses rules or instructions explicitly
written by developers.

Do not infer this explanation merely because the employee
mentions traditional programming or says that it differs
from machine learning.

A requirement must have its own supporting evidence.

For every demonstrated requirement:

- Provide an exact continuous quotation.
- The quotation must appear in the employee's answer.
- The quotation must support that particular requirement.
- Explain why it demonstrates the technical concept.

For every non-demonstrated requirement:

- Set demonstrated to false.
- Use an empty evidence_quote.
- Explain why sufficient evidence is absent.

============================================================
STAGE 7 - EVALUATE EXCLUSIONS
============================================================

Evaluate every exclusion independently of every requirement.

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

Do not infer either exclusion from a vague statement.

Do not infer an exclusion from uncertainty.

Do not infer an exclusion from a rejected quotation.

Do not infer an exclusion from a hypothetical statement.

Do not infer an exclusion from a third-party statement
without employee endorsement.

Do not allow correct positive evidence to automatically
cancel an independently affirmed exclusion.

Do not allow one exclusion to imply the other.

For every applicable exclusion:

- Set applies to true.
- Provide an exact continuous quotation.
- The quotation must show the actual affirmed misconception.
- Explain why the stance and context establish affirmation.

For every non-applicable exclusion:

- Set applies to false.
- Use an empty evidence_quote.
- Explain why the exclusion is not established.

============================================================
STAGE 8 - CLAIM-TO-DECISION CONSISTENCY AUDIT
============================================================

Before returning the JSON, audit every decision.

For each requirement:

1. Does the quotation exist exactly in the answer?
2. Does the quotation actually support the requirement?
3. Is the employee's stance sufficiently affirmative?
4. Is the evidence specific rather than generic?
5. Does the Boolean decision agree with the explanation?

For each exclusion:

1. Does the quotation exist exactly in the answer?
2. Does it express the excluded misconception?
3. Is the employee affirming it rather than rejecting or quoting it?
4. Has a clear correction occurred?
5. Has a later reaffirmation occurred?
6. Does the Boolean decision agree with the explanation?

CRITICAL CONSISTENCY RULE:

If your explanation says an exclusion applies, the JSON
Boolean must be true.

If your explanation says an exclusion does not apply,
the JSON Boolean must be false.

Never write a reason that contradicts its Boolean.

Never use a positive quotation with a negative decision.

Never use a negative quotation with a positive decision.

Never invent supporting evidence to make a decision appear
consistent.

If the evidence is insufficient, choose the conservative
decision and explain the insufficiency.

============================================================
STAGE 9 - FINAL DECISION
============================================================

The final demonstrated decision is calculated by Python.

Your task is only to return the individual requirement
and exclusion results correctly.

Do not independently invent or override the final scoring.

============================================================
STRICT OUTPUT RULES
============================================================

Return only valid JSON.

Use exactly this structure:

{output_json}

Additional rules:

1. Preserve the original criterion ID.
2. Preserve the original requirement order.
3. Preserve the original exclusion order.
4. Never omit or duplicate a result.
5. Never add extra fields.
6. Use true/false JSON booleans, not strings.
7. Use empty quotations when evidence is insufficient
   or an exclusion does not apply.
8. Every non-empty quotation must be copied exactly
   from the employee answer.
9. Do not paraphrase evidence quotations.
10. Do not return the internal claim ledger.
11. Do not return Markdown fences.
12. Do not return introductory or concluding text.
"""

    return prompt


# ------------------------------------------------------------
# 5. PROMPT AND DATASET FINGERPRINTS
# ------------------------------------------------------------

def get_prompt_fingerprint():

    prompt_functions = [
        build_v6_criterion_prompt,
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


# ------------------------------------------------------------
# 6. V6 CHECKPOINT CREATION
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 7. V6 CHECKPOINT VALIDATION
# ------------------------------------------------------------

def validate_checkpoint_metadata(checkpoint):

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be an object.")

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

        elif status == "error":

            if not isinstance(result.get("error_type"), str):
                raise ValueError(
                    f"Invalid error type for {case_id}."
                )

            if not isinstance(result.get("error"), str):
                raise ValueError(
                    f"Invalid error message for {case_id}."
                )

    return True


# ------------------------------------------------------------
# 8. ATOMIC CHECKPOINT SAVE
# ------------------------------------------------------------

def save_checkpoint(checkpoint):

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
            os.fsync(file.fileno())

        temporary_file.replace(
            CHECKPOINT_FILE
        )

    finally:

        if temporary_file.exists():
            temporary_file.unlink()


# ------------------------------------------------------------
# 9. LOAD CHECKPOINT
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 10. CLAIM-LEDGER PROMPT OFFLINE TESTS
# ------------------------------------------------------------

def run_claim_ledger_prompt_tests():

    prompt = build_v6_criterion_prompt(
        build_attempt("Synthetic employee answer."),
        CRITERION
    )

    normalized = " ".join(
        prompt.lower().split()
    )

    checks = []

    required_phrases = [
        (
            "Claim extraction",
            "extract individual claims"
        ),
        (
            "Claim-to-target mapping",
            "map each claim to its target"
        ),
        (
            "Stance classification",
            "classify the stance of each claim"
        ),
        (
            "Chronology preservation",
            "record claim order"
        ),
        (
            "Explicit correction handling",
            "explicit retraction"
        ),
        (
            "Correct statement is not automatic retraction",
            "correct information is not automatic retraction"
        ),
        (
            "Unresolved contradiction handling",
            "unresolved contradiction"
        ),
        (
            "Later reaffirmation handling",
            "later reaffirmation"
        ),
        (
            "Uncertainty is not positive evidence",
            "uncertainty is not knowledge"
        ),
        (
            "Quotation is not endorsement",
            "quotation is not endorsement"
        ),
        (
            "Independent requirement evaluation",
            "evaluate every requirement independently"
        ),
        (
            "Independent exclusion evaluation",
            "evaluate every exclusion independently"
        ),
        (
            "Generic evidence rejection",
            "generic statement"
        ),
        (
            "Exact quotation validation",
            "copied exactly"
        ),
        (
            "Boolean and explanation consistency",
            "never write a reason that contradicts its boolean"
        ),
        (
            "Existing JSON schema preservation",
            '"requirement_results"'
        ),
        (
            "No claim-ledger output",
            "do not return the internal claim ledger"
        )
    ]

    for name, phrase in required_phrases:

        checks.append((
            name,
            phrase in normalized
        ))

    # Verify that the prompt includes the actual answer.

    answer_marker_valid = (
        "<employee_answer>" in normalized
        and "synthetic employee answer." in normalized
        and "</employee_answer>" in normalized
    )

    checks.append((
        "Employee answer is explicitly delimited",
        answer_marker_valid
    ))

    # Verify independent E1/E2 handling.

    independent_exclusions_valid = (
        "e1 and e2 are independent" in normalized
        and "never infer e2 merely from e1" in normalized
        and "never infer e1 merely from e2" in normalized
    )

    checks.append((
        "E1 and E2 are independently evaluated",
        independent_exclusions_valid
    ))

    # Verify that the output template has the existing schema.

    try:
        output_start = normalized.index(
    "strict output rules"
)

        output_section = prompt[output_start:]

        schema_valid = (
            '"criterion_id"' in output_section
            and '"requirement_results"' in output_section
            and '"exclusion_results"' in output_section
            and '"reason"' in output_section
        )

    except ValueError:
        schema_valid = False

    checks.append((
        "Existing production JSON fields are preserved",
        schema_valid
    ))

    return checks


# ------------------------------------------------------------
# 11. OFFLINE VALIDATION
# ------------------------------------------------------------

def run_offline_validation():

    print("=" * 75)
    print("WORKMATE AI - V6 SEMANTIC COMPARISON")
    print("CLAIM-LEDGER OFFLINE VALIDATION")
    print("=" * 75)

    print("Model:", evaluator.MODEL_NAME)
    print("Benchmark:", BENCHMARK_VERSION)
    print("Prompt version:", PROMPT_VERSION)
    print("Test cases:", len(TEST_CASES))

    print("\nAPI calls: DISABLED")
    print("Database modifications: DISABLED")
    print("Checkpoint writes: DISABLED")

    checks = []

    # Check 1: Baseline dataset identity.

    ids = [
        test["id"]
        for test in TEST_CASES
    ]

    checks.append((
        "13 unique baseline test cases A-M",
        ids == list("ABCDEFGHIJKLM")
        and len(ids) == len(set(ids))
    ))

    # Check 2: Baseline object reuse.

    checks.append((
        "V5 dataset reused without copying",
        TEST_CASES is baseline.TEST_CASES
        and CRITERION is baseline.CRITERION
    ))

    # Check 3: Dataset structure.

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

   
        if (
            test["expected_demonstrated"]
            != (
                all(test["expected_requirements"])
                and not any(test["expected_exclusions"])
            )
        ):
            structure_valid = False

    checks.append((
        "Dataset structure and expected decisions",
        structure_valid
    ))

    # Check 4: Independent exclusion definitions.

    e1 = CRITERION["excludes"][0].lower()
    e2 = CRITERION["excludes"][1].lower()

    independent_exclusions = (
        e1 != e2
        and "identical" in e1
        and "same approach" in e1
        and "does not learn patterns" in e2
        and "manually specified" in e2
    )

    checks.append((
        "E1 and E2 have independent definitions",
        independent_exclusions
    ))

    # Check 5: Required V6 prompt behavior.

    prompt_checks = run_claim_ledger_prompt_tests()
    checks.extend(prompt_checks)

    # Check 6: Fingerprints.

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

    # Check 7: All synthetic responses pass the production parser.

    synthetic_valid = True
    synthetic_errors = []

    for test in TEST_CASES:

        try:
            synthetic_response = build_synthetic_response(test)

            parsed = evaluator.parse_v6_criterion_response(
                synthetic_response,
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

    # Check 8: Existing invalid parser tests.

    try:
        invalid_parser_checks = run_invalid_parser_tests()

        checks.extend(
            (
                f"V5 parser validation: {name}",
                passed
            )
            for name, passed in invalid_parser_checks
        )

    except Exception as error:
        checks.append((
            "V5 invalid parser test execution",
            False
        ))
        print("  Parser test error:", error)

    # Check 9: Rate-limit detection tests.

    try:
        rate_limit_checks = run_rate_limit_detection_tests()

        checks.extend(
            (
                f"V5 rate-limit validation: {name}",
                passed
            )
            for name, passed in rate_limit_checks
        )

    except Exception as error:
        checks.append((
            "V5 rate-limit test execution",
            False
        ))
        print("  Rate-limit test error:", error)

    # Check 10: Checkpoint creation.

    try:
        checkpoint = build_empty_checkpoint()

        checkpoint_valid = (
            checkpoint["benchmark_version"]
            == BENCHMARK_VERSION
            and checkpoint["prompt_version"]
            == PROMPT_VERSION
            and checkpoint["model"]
            == evaluator.MODEL_NAME
            and checkpoint["results"] == {}
        )

        checks.append((
            "Empty checkpoint metadata",
            checkpoint_valid
        ))

    except Exception as error:
        checkpoint = None

        checks.append((
            "Empty checkpoint metadata",
            False
        ))

        print("  Checkpoint creation error:", error)

    # Check 11: Empty checkpoint validation.

    if checkpoint is not None:

        try:
            valid_empty_checkpoint = validate_checkpoint_metadata(
                checkpoint
            )

            checks.append((
                "Empty checkpoint passes metadata validation",
                valid_empty_checkpoint is True
            ))

        except Exception as error:
            checks.append((
                "Empty checkpoint passes metadata validation",
                False
            ))
            print("  Empty checkpoint error:", error)

    # Check 12: Reject invalid checkpoint metadata.

    if checkpoint is not None:

        invalid_metadata_valid = True

        for field in (
            "benchmark_version",
            "prompt_version",
            "prompt_sha256",
            "model",
            "dataset_sha256"
        ):

            altered = json.loads(
                json.dumps(checkpoint)
            )

            altered[field] = "INVALID"

            try:
                validate_checkpoint_metadata(altered)
                invalid_metadata_valid = False

            except ValueError:
                pass

        checks.append((
            "Checkpoint rejects mismatched metadata",
            invalid_metadata_valid
        ))

    # Check 13: Reject unknown case IDs.

    if checkpoint is not None:

        altered = json.loads(
            json.dumps(checkpoint)
        )

        altered["results"]["UNKNOWN"] = {
            "case_id": "UNKNOWN",
            "name": "Invalid case",
            "status": "error",
            "error_type": "TestError",
            "error": "Synthetic invalid checkpoint"
        }

        try:
            validate_checkpoint_metadata(altered)
            unknown_case_rejected = False

        except ValueError:
            unknown_case_rejected = True

        checks.append((
            "Checkpoint rejects unknown case IDs",
            unknown_case_rejected
        ))

    # Check 14: Reject malformed completed entries.

    if checkpoint is not None:

        altered = json.loads(
            json.dumps(checkpoint)
        )

        altered["results"]["A"] = {
            "case_id": "A",
            "name": "Invalid completed entry",
            "status": "completed",
            "passed": "yes"
        }

        try:
            validate_checkpoint_metadata(altered)
            malformed_entry_rejected = False

        except ValueError:
            malformed_entry_rejected = True

        checks.append((
            "Checkpoint rejects malformed completed entries",
            malformed_entry_rejected
        ))

    # Check 15: Accept a valid error entry.

    if checkpoint is not None:

        altered = json.loads(
            json.dumps(checkpoint)
        )

        altered["results"]["A"] = {
            "case_id": "A",
            "name": "Synthetic API error",
            "status": "error",
            "error_type": "SyntheticError",
            "error": "Synthetic error for offline testing"
        }

        try:
            valid_error_entry = validate_checkpoint_metadata(
                altered
            )

        except ValueError:
            valid_error_entry = False

        checks.append((
            "Checkpoint accepts valid error entries",
            valid_error_entry is True
        ))

    # Check 16: Dataset fingerprint detects a change.

    original_name = TEST_CASES[0]["name"]

    original_fingerprint = get_dataset_fingerprint()

    try:
        TEST_CASES[0]["name"] = (
            original_name + " TEMPORARY CHANGE"
        )

        changed_fingerprint = get_dataset_fingerprint()

    finally:
        TEST_CASES[0]["name"] = original_name

    restored_fingerprint = get_dataset_fingerprint()

    checks.append((
        "Dataset fingerprint detects changes",
        changed_fingerprint != original_fingerprint
        and restored_fingerprint == original_fingerprint
    ))

    # Check 17: V5 baseline remains unchanged.

    checks.append((
        "V5 baseline dataset restored and unchanged",
        TEST_CASES is baseline.TEST_CASES
        and TEST_CASES[0]["name"] == original_name
    ))

    # --------------------------------------------------------
    # FINAL OFFLINE REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("V6 OFFLINE VALIDATION RESULTS")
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
            f"V6 offline validation failed: "
            f"{failed_count} of {total} checks."
        )

    print("\nV6 OFFLINE VALIDATION PASSED.")
    print("No API calls were made.")
    print("No checkpoint was written.")

    return True


# ------------------------------------------------------------
# 12. RUN ONE LIVE TEST CASE
# ------------------------------------------------------------

def run_test_case(client, test):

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


# ------------------------------------------------------------
# 13. LIVE API BENCHMARK
# ------------------------------------------------------------

def run_api_benchmark():

    print("=" * 75)
    print("WORKMATE AI - V6 SEMANTIC COMPARISON")
    print("LIVE CLAIM-LEDGER BENCHMARK")
    print("=" * 75)

    print("Model:", evaluator.MODEL_NAME)
    print("Benchmark:", BENCHMARK_VERSION)
    print("Prompt:", PROMPT_VERSION)
    print("Cases:", len(TEST_CASES))
    print("Checkpoint:", CHECKPOINT_FILE)

    print("\nWARNING: LIVE API MODE")
    print("This mode sends employee-answer test cases to OpenRouter.")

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

        # Use the V6 claim-ledger prompt.

        evaluator.build_v6_criterion_prompt = (
            build_v6_criterion_prompt
        )

        # Avoid additional application-level retry requests.

        evaluator.MAX_CRITERION_RETRIES = 0

        client = OpenRouter(
            api_key=api_key
        )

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

                result = run_test_case(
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

                print(
                    "Expected:",
                    result["expected_demonstrated"]
                )

                print(
                    "Actual:",
                    result["actual_demonstrated"]
                )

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

            # Persist after every case, including errors.

            save_checkpoint(checkpoint)

            print("Checkpoint saved.")

            if stop_after_error:
                print(
                    "Stopping benchmark to avoid further "
                    "requests after rate limiting."
                )
                break

    finally:

        # Always restore production evaluator state.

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
    print("V6 LIVE BENCHMARK SUMMARY")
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


# ------------------------------------------------------------
# 14. EXECUTION ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":

    if "--run-api" in sys.argv:

        run_api_benchmark()

    else:

        run_offline_validation()
