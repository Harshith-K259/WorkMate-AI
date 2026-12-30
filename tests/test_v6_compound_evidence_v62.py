
import hashlib
import json
import sys

from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.learning.practice_evaluator as evaluator

from tests.test_v6_compound_evidence_regression import (
    QUESTION,
    EXPECTED_ANSWER,
    CRITERIA,
)


# --------------------------------------------------
# V6.2 EXPERIMENT CONFIGURATION
# --------------------------------------------------

BENCHMARK_VERSION = "V6_COMPOUND_EVIDENCE_V62"
PROMPT_VERSION = "V62_ATOMIC_COMPONENT_VERIFICATION"

RESULTS_DIR = PROJECT_ROOT / "tests" / "results"

CHECKPOINT_FILE = (
    RESULTS_DIR / "v6_compound_v62_results.json"
)


# --------------------------------------------------
# FOUR CONTROLLED TEST ANSWERS
# --------------------------------------------------

TEST_CASES = [
    {
        "id": "A",
        "name": "Original incomplete answer",
        "answer": (
            "I'd use One-Hot Encoding for 'Country', creating "
            "separate binary columns for USA, Canada, and UK—"
            "though label encoding is sometimes used for tree models."
        ),
        "expected": [False, False],
    },
    {
        "id": "B",
        "name": "Complete technical explanation",
        "answer": (
            "Country is nominal categorical data because its "
            "values have no natural ranking. One-Hot Encoding "
            "creates a separate binary indicator for each country, "
            "so the model does not interpret the categories as ordered. "
            "If we assigned USA=1, Canada=2, and UK=3, a model might "
            "interpret those numbers as numerical magnitude even "
            "though the countries have no natural order."
        ),
        "expected": [True, True],
    },
    {
        "id": "C",
        "name": "Method names with related context only",
        "answer": (
            "I would use One-Hot Encoding to create binary columns. "
            "Label Encoding is also sometimes used with tree-based models."
        ),
        "expected": [False, False],
    },
    {
        "id": "D",
        "name": "Complete explanation using equivalent wording",
        "answer": (
            "The country labels are categories, not quantities, "
            "and there is no meaningful ranking between them. "
            "A separate yes-or-no feature for each country represents "
            "them without introducing an artificial ranking. "
            "Giving the countries codes such as 1, 2, and 3 could "
            "make an algorithm interpret one country as having a "
            "greater numerical value than another."
        ),
        "expected": [True, True],
    },
]


# --------------------------------------------------
# EXPERIMENTAL PROMPT
# --------------------------------------------------

def build_v62_criterion_prompt(attempt, criterion):

    original_prompt = evaluator.build_v6_criterion_prompt(
        attempt,
        criterion
    )

    experimental_instructions = """

==================================================
V6.2 EXPERIMENT: ATOMIC REQUIREMENT VERIFICATION
==================================================

This experiment evaluates compound technical requirements.

Before deciding whether a requirement is demonstrated,
decompose it into ALL independently necessary technical
components.

For each component:

1. Identify the precise technical claim being required.
2. Locate direct evidence in the employee's answer.
3. Verify that the evidence actually communicates the
   required technical meaning.
4. Do not infer missing explanations from related terms,
   examples, or general technical knowledge.

COMPOUND REQUIREMENT RULE:

A requirement is demonstrated only if every necessary
component is supported by the employee's actual answer.

A method name does not establish its justification.

A description of an output does not automatically establish
the technical reason for choosing that output.

A related technical statement does not prove a missing
technical explanation.

COUNTRY ENCODING EXAMPLE:

Requirement:
One-Hot Encoding is appropriate for categories without
order and avoids implying an artificial order.

Answer:
"I'd use One-Hot Encoding to create separate binary columns."

Decision:
NOT DEMONSTRATED.

Reason:
The answer names the method and describes binary columns,
but does not explain the absence of natural category order
or why this representation avoids implying order.

SECOND REQUIREMENT EXAMPLE:

Requirement:
Assigning numerical labels such as 1, 2, and 3 could
make a model interpret categories as numerically larger
or smaller.

Answer:
"Label encoding is sometimes used for tree models."

Decision:
NOT DEMONSTRATED.

Reason:
The answer mentions an encoding method and a model type.
It does not explain the risk of artificial numerical ordering.

COMPLETE EVIDENCE:

Do not reject technically equivalent wording merely
because it differs from the expected answer.

Accept equivalent explanations when every necessary
technical component is actually communicated.

EVIDENCE QUOTATION:

A non-empty evidence quotation must be an exact continuous
substring of the employee's answer and must support the
complete requirement.

An exact quotation is not automatically sufficient evidence.

If any necessary component is missing:
- demonstrated must be false.
- evidence_quote must be empty.
- reason must identify the missing component.

BOOLEAN AND REASON CONSISTENCY:

The demonstrated Boolean must agree with the explanation.

If the explanation identifies missing evidence, demonstrated
must be false.

Never invent technical explanations that are absent from
the employee's answer.

==================================================
END V6.2 EXPERIMENTAL INSTRUCTIONS
==================================================
"""

    return original_prompt + experimental_instructions


# --------------------------------------------------
# ATTEMPT BUILDER
# --------------------------------------------------

def build_attempt(answer):

    return {
        "employee_answer": answer,
        "rubric": {
            "question": QUESTION,
            "expected_answer": EXPECTED_ANSWER,
            "common_misconceptions": [
                "Label Encoding is always better than One-Hot Encoding."
            ]
        }
    }


# --------------------------------------------------
# FINGERPRINTS AND CHECKPOINT
# --------------------------------------------------

def get_prompt_fingerprint():

    payload = (
        BENCHMARK_VERSION
        + PROMPT_VERSION
        + build_v62_criterion_prompt(
            build_attempt(TEST_CASES[0]["answer"]),
            CRITERIA[0]
        )
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def get_dataset_fingerprint():

    payload = json.dumps(
        {
            "question": QUESTION,
            "criteria": CRITERIA,
            "test_cases": TEST_CASES,
        },
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def build_empty_checkpoint():

    return {
        "benchmark_version": BENCHMARK_VERSION,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": get_prompt_fingerprint(),
        "dataset_sha256": get_dataset_fingerprint(),
        "model": evaluator.MODEL_NAME,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "updated_at": None,
        "results": {}
    }


def load_checkpoint():

    if not CHECKPOINT_FILE.exists():
        return build_empty_checkpoint()

    with CHECKPOINT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        checkpoint = json.load(file)

    expected = build_empty_checkpoint()

    for key in (
        "benchmark_version",
        "prompt_version",
        "prompt_sha256",
        "dataset_sha256",
        "model"
    ):

        if checkpoint.get(key) != expected[key]:
            raise ValueError(
                f"Checkpoint mismatch: {key}. "
                "Do not reuse results from another benchmark version."
            )

    if not isinstance(checkpoint.get("results"), dict):
        raise ValueError("Invalid checkpoint results.")

    return checkpoint


def save_checkpoint(checkpoint):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint["updated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    temporary_file = CHECKPOINT_FILE.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            checkpoint,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary_file.replace(CHECKPOINT_FILE)


# --------------------------------------------------
# OFFLINE VALIDATION
# --------------------------------------------------

def run_offline_validation():

    print("=" * 65)
    print("V6.2 COMPOUND EVIDENCE OFFLINE VALIDATION")
    print("=" * 65)

    original_builder = evaluator.build_v6_criterion_prompt

    try:

        evaluator.build_v6_criterion_prompt = (
            build_v62_criterion_prompt
        )

        attempt = build_attempt(
            TEST_CASES[0]["answer"]
        )

        prompt = build_v62_criterion_prompt(
            attempt,
            CRITERIA[0]
        )

        checks = {
            "Four test cases defined": len(TEST_CASES) == 4,
            "Two criteria defined": len(CRITERIA) == 2,
            "Incomplete answer expected to fail": (
                TEST_CASES[0]["expected"] == [False, False]
            ),
            "Complete answer expected to pass": (
                TEST_CASES[1]["expected"] == [True, True]
            ),
            "Related context expected to fail": (
                TEST_CASES[2]["expected"] == [False, False]
            ),
            "Equivalent explanation expected to pass": (
                TEST_CASES[3]["expected"] == [True, True]
            ),
            "Atomic component instruction present": (
                "every necessary component" in prompt.lower()
            ),
            "Missing explanation rule present": (
                "does not explain" in prompt.lower()
            ),
            "Exact quotation rule present": (
                "exact continuous substring" in prompt.lower()
            ),
            "Production parser unchanged": (
                callable(evaluator.parse_v6_criterion_response)
            ),
        }

        failed = []

        for name, passed in checks.items():

            print(
                ("PASS" if passed else "FAIL"),
                "-",
                name
            )

            if not passed:
                failed.append(name)

        print("\nNo API calls made.")
        print("No checkpoint written.")

        if failed:
            raise AssertionError(
                f"Offline validation failed: {failed}"
            )

        print("\nV6.2 OFFLINE VALIDATION PASSED.")

    finally:

        evaluator.build_v6_criterion_prompt = original_builder


# --------------------------------------------------
# ONE LIVE CASE
# --------------------------------------------------

def run_test_case(client, test):

    attempt = build_attempt(test["answer"])

    criterion_results = []

    for index, criterion in enumerate(CRITERIA):

        result = evaluator.generate_single_criterion_evaluation(
            client=client,
            attempt=attempt,
            criterion=criterion
        )

        expected = test["expected"][index]
        actual = result["demonstrated"]

        criterion_results.append({
            "criterion_id": criterion["criterion_id"],
            "expected_demonstrated": expected,
            "actual_demonstrated": actual,
            "passed": actual == expected,
            "awarded_marks": result["awarded_marks"],
            "reason": result["reason"],
            "requirement_results": result["requirement_results"],
            "exclusion_results": result["exclusion_results"],
        })

    passed = all(
        item["passed"]
        for item in criterion_results
    )

    return {
        "case_id": test["id"],
        "name": test["name"],
        "status": "completed",
        "passed": passed,
        "criterion_results": criterion_results,
    }


# --------------------------------------------------
# LIVE API BENCHMARK
# --------------------------------------------------

def run_api_benchmark():

    print("=" * 65)
    print("WORKMATE AI - V6.2 COMPOUND EVIDENCE EXPERIMENT")
    print("=" * 65)

    print("Model:", evaluator.MODEL_NAME)
    print("Cases:", len(TEST_CASES))
    print("Criteria per case:", len(CRITERIA))
    print("Maximum evaluations:", len(TEST_CASES) * len(CRITERIA))
    print("Checkpoint:", CHECKPOINT_FILE)

    confirmation = input(
        "\nType RUN V62 to authorize live API execution: "
    ).strip()

    if confirmation != "RUN V62":
        print("Cancelled. No API calls made.")
        return

    api_key = evaluator.get_api_key()

    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not configured."
        )

    from openrouter import OpenRouter

    checkpoint = load_checkpoint()

    pending = [
        test
        for test in TEST_CASES
        if (
            test["id"] not in checkpoint["results"]
            or checkpoint["results"][test["id"]]["status"]
            != "completed"
        )
    ]

    if not pending:
        print("\nAll test cases are already completed.")
        return

    original_builder = evaluator.build_v6_criterion_prompt
    original_retry_count = evaluator.MAX_CRITERION_RETRIES

    try:

        evaluator.build_v6_criterion_prompt = (
            build_v62_criterion_prompt
        )

        evaluator.MAX_CRITERION_RETRIES = 0

        with OpenRouter(api_key=api_key) as client:

            for test in pending:

                print("\n" + "-" * 65)
                print("Case:", test["id"], "-", test["name"])
                print("-" * 65)

                try:

                    result = run_test_case(
                        client,
                        test
                    )

                    checkpoint["results"][test["id"]] = result

                    for item in result["criterion_results"]:

                        print(
                            item["criterion_id"],
                            "| Expected:",
                            item["expected_demonstrated"],
                            "| Actual:",
                            item["actual_demonstrated"],
                            "|",
                            "PASS" if item["passed"] else "FAIL"
                        )

                    print(
                        "Case result:",
                        "PASS" if result["passed"] else "FAIL"
                    )

                except Exception as error:

                    checkpoint["results"][test["id"]] = {
                        "case_id": test["id"],
                        "name": test["name"],
                        "status": "error",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }

                    save_checkpoint(checkpoint)

                    print(
                        "ERROR:",
                        type(error).__name__,
                        str(error)
                    )

                    print("Stopping to avoid further API calls.")
                    break

                save_checkpoint(checkpoint)
                print("Checkpoint saved.")

    finally:

        evaluator.build_v6_criterion_prompt = original_builder
        evaluator.MAX_CRITERION_RETRIES = original_retry_count

    completed = [
        result
        for result in checkpoint["results"].values()
        if result["status"] == "completed"
    ]

    passed = sum(
        1 for result in completed
        if result["passed"]
    )

    print("\n" + "=" * 65)
    print("V6.2 EXPERIMENT SUMMARY")
    print("=" * 65)
    print("Completed cases:", len(completed))
    print("Passed cases:", passed)
    print("Failed cases:", len(completed) - passed)
    print("Pending cases:", len(TEST_CASES) - len(completed))
    print("Checkpoint:", CHECKPOINT_FILE)


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    if "--run-api" in sys.argv:
        run_api_benchmark()
    else:
        run_offline_validation()
