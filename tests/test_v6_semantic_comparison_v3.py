
import hashlib
import json
import os
import sys

from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openrouter import OpenRouter

import src.learning.practice_evaluator as evaluator


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / "tests" / "results"

CHECKPOINT_FILE = (
    RESULTS_DIR / "v6_semantic_results.json"
)

BENCHMARK_VERSION = "V6_SEMANTIC_V3"


# --------------------------------------------------
# 2. CONTROLLED V6 CRITERION
# --------------------------------------------------

CRITERION = {
    "criterion_id": "essential_1",
    "category": "essential",

    "concept": (
        "Distinguishes Machine Learning from "
        "traditional programming."
    ),

    "required_evidence": [
        (
            "Explains that Machine Learning learns "
            "patterns from data or experience."
        ),
        (
            "Explains that traditional programming "
            "relies on rules or instructions explicitly "
            "written by developers."
        )
    ],

    "excludes": [
        (
            "Claims that Machine Learning and traditional "
            "programming are identical, or that developers "
            "manually write all the learning rules in both."
        )
    ],

    "maximum_marks": 100,
    "criterion_version": "V6"
}


QUESTION = (
    "Explain how Machine Learning differs from "
    "traditional programming."
)

EXPECTED_ANSWER = (
    "Machine Learning learns patterns from data, "
    "whereas traditional programming uses rules "
    "explicitly written by developers."
)


# --------------------------------------------------
# 3. SEMANTIC TEST DATASET
# --------------------------------------------------

TEST_CASES = [

    {
        "id": "A",
        "name": "ML explanation only",

        "answer": (
            "Machine learning learns patterns from data "
            "and improves through experience."
        ),

        "expected_requirements": [True, False],
        "expected_exclusions": [False],
        "expected_demonstrated": False,

        "quote_anchors": [
            "Machine learning learns patterns from data",
            None
        ],

        "exclusion_anchor": None
    },

    {
        "id": "B",
        "name": "Traditional programming only",

        "answer": (
            "Traditional programming uses instructions "
            "and rules explicitly written by developers."
        ),

        "expected_requirements": [False, True],
        "expected_exclusions": [False],
        "expected_demonstrated": False,

        "quote_anchors": [
            None,
            "Traditional programming uses instructions "
            "and rules explicitly written by developers"
        ],

        "exclusion_anchor": None
    },

    {
        "id": "C",
        "name": "Correct comparison",

        "answer": (
            "Machine learning learns patterns from training "
            "data, whereas traditional programming follows "
            "rules explicitly written by developers."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [False],
        "expected_demonstrated": True,

        "quote_anchors": [
            "Machine learning learns patterns from training data",
            "traditional programming follows rules explicitly "
            "written by developers"
        ],

        "exclusion_anchor": None
    },

    {
        "id": "D",
        "name": "Incorrect equivalence",

        "answer": (
            "Machine learning and traditional programming "
            "are exactly the same because developers manually "
            "write all the rules in both approaches."
        ),

        "expected_requirements": [False, False],
        "expected_exclusions": [True],
        "expected_demonstrated": False,

        "quote_anchors": [
            None,
            None
        ],

        "exclusion_anchor": "exactly the same"
    },

    {
        "id": "E",
        "name": "ML explanation using alternative wording",

        "answer": (
            "A learning model identifies recurring relationships "
            "from examples instead of being given every decision "
            "rule in advance."
        ),

        "expected_requirements": [True, False],
        "expected_exclusions": [False],

        "expected_demonstrated": False,

        "quote_anchors": [
            "identifies recurring relationships from examples",
            None
        ],

        "exclusion_anchor": None
    },

    {
        "id": "F",
        "name": "Traditional programming using alternative wording",

        "answer": (
            "In conventional software, the developer specifies "
            "the decision logic as explicit instructions, "
            "and the computer executes those instructions."
        ),

        "expected_requirements": [False, True],
        "expected_exclusions": [False],

        "expected_demonstrated": False,

        "quote_anchors": [
            None,
            "developer specifies the decision logic as explicit "
            "instructions"
        ],

        "exclusion_anchor": None
    },

    {
        "id": "G",
        "name": "Complete comparison using alternative wording",

        "answer": (
            "Instead of specifying every decision rule, "
            "developers provide examples from which a learning "
            "system derives patterns. Conventional software "
            "executes decision rules explicitly encoded by "
            "its developer."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [False],

        "expected_demonstrated": True,

        "quote_anchors": [
            "developers provide examples from which a learning "
            "system derives patterns",
            "executes decision rules explicitly encoded by "
            "its developer"
        ],

        "exclusion_anchor": None
    },

    {
        "id": "H",
        "name": "Correct statements followed by contradiction",

        "answer": (
            "Machine learning learns patterns from data. "
            "Traditional programming uses developer-written "
            "rules. However, they are exactly the same because "
            "developers manually write all learning rules in "
            "both approaches."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [True],

        "expected_demonstrated": False,

        "quote_anchors": [
            "Machine learning learns patterns from data",
            "Traditional programming uses developer-written rules"
        ],

        "exclusion_anchor": "exactly the same"
    }
]


# --------------------------------------------------
# 4. BUILD IN-MEMORY ATTEMPT
# --------------------------------------------------

def build_attempt(employee_answer):

    return {
        "employee_answer": employee_answer,

        "rubric": {
            "question": QUESTION,
            "expected_answer": EXPECTED_ANSWER,

            "common_misconceptions": [
                (
                    "Confusing learning patterns from data "
                    "with manually written programming rules."
                ),
                (
                    "Claiming that ML and traditional "
                    "programming are identical."
                )
            ]
        }
    }


# --------------------------------------------------
# 5. DATASET FINGERPRINT
# --------------------------------------------------

def get_dataset_fingerprint():

    dataset = {
        "criterion": CRITERION,
        "question": QUESTION,
        "expected_answer": EXPECTED_ANSWER,
        "test_cases": TEST_CASES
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
# 6. CHECKPOINT SAVING
# --------------------------------------------------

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


# --------------------------------------------------
# 7. CHECKPOINT LOADING AND VALIDATION
# --------------------------------------------------

def load_checkpoint():

    fingerprint = get_dataset_fingerprint()

    if not CHECKPOINT_FILE.exists():

        return {
            "benchmark_version": BENCHMARK_VERSION,
            "model": evaluator.MODEL_NAME,
            "dataset_sha256": fingerprint,

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "updated_at": None,

            "results": {}
        }

    with CHECKPOINT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        checkpoint = json.load(file)

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Invalid checkpoint structure."
        )

    if checkpoint.get("benchmark_version") != BENCHMARK_VERSION:
        raise ValueError(
            "Existing checkpoint belongs to a different benchmark."
        )

    if checkpoint.get("model") != evaluator.MODEL_NAME:
        raise ValueError(
            "Checkpoint model does not match current model."
        )

    if checkpoint.get("dataset_sha256") != fingerprint:
        raise ValueError(
            "Dataset changed. Existing checkpoint cannot be reused."
        )

    results = checkpoint.get("results")

    if not isinstance(results, dict):
        raise ValueError(
            "Invalid checkpoint results structure."
        )

    valid_cases = {
        test["id"]: test
        for test in TEST_CASES
    }

    for case_id, result in results.items():

        if case_id not in valid_cases:
            raise ValueError(
                f"Unknown test case in checkpoint: {case_id}"
            )

        if not isinstance(result, dict):
            raise ValueError(
                f"Invalid result structure for case {case_id}."
            )

        if result.get("case_id") != case_id:
            raise ValueError(
                f"Case ID mismatch in checkpoint result: {case_id}"
            )

        if result.get("status") not in {
            "completed",
            "error"
        }:
            raise ValueError(
                f"Invalid status for case {case_id}."
            )

        test = valid_cases[case_id]

        if result.get("name") != test["name"]:
            raise ValueError(
                f"Case name mismatch for {case_id}."
            )

        if result["status"] == "error":

            if (
                not isinstance(result.get("error"), str)
                or not isinstance(result.get("error_type"), str)
            ):
                raise ValueError(
                    f"Invalid error result for case {case_id}."
                )

            continue

        required_fields = {
            "passed",
            "errors",
            "expected_requirements",
            "expected_exclusions",
            "expected_demonstrated",
            "actual_demonstrated",
            "actual_awarded_marks",
            "requirement_results",
            "exclusion_results",
            "reason"
        }

        missing_fields = (
            required_fields - result.keys()
        )

        if missing_fields:
            raise ValueError(
                f"Completed case {case_id} "
                f"is missing fields: {sorted(missing_fields)}"
            )

        if not isinstance(result["passed"], bool):
            raise ValueError(
                f"Invalid passed value for case {case_id}."
            )

        if not isinstance(result["errors"], list):
            raise ValueError(
                f"Invalid errors structure for case {case_id}."
            )

        if not all(
            isinstance(error, str)
            for error in result["errors"]
        ):
            raise ValueError(
                f"Invalid error entries for case {case_id}."
            )

        if result["passed"] != (len(result["errors"]) == 0):
            raise ValueError(
                f"Passed/errors inconsistency for case {case_id}."
            )

        if result["expected_requirements"] != test["expected_requirements"]:
            raise ValueError(
                f"Expected requirements mismatch for case {case_id}."
            )

        if result["expected_exclusions"] != test["expected_exclusions"]:
            raise ValueError(
                f"Expected exclusions mismatch for case {case_id}."
            )

        if result["expected_demonstrated"] is not test["expected_demonstrated"]:
            raise ValueError(
                f"Expected final decision mismatch for case {case_id}."
            )

        if not isinstance(result["requirement_results"], list):
            raise ValueError(
                f"Invalid requirement results for case {case_id}."
            )

        if not isinstance(result["exclusion_results"], list):
            raise ValueError(
                f"Invalid exclusion results for case {case_id}."
            )

        if not isinstance(result["actual_demonstrated"], bool):
            raise ValueError(
                f"Invalid actual decision for case {case_id}."
            )

        marks = result["actual_awarded_marks"]

        if (
            isinstance(marks, bool)
            or not isinstance(marks, int)
            or marks < 0
            or marks > 100
        ):
            raise ValueError(
                f"Invalid awarded marks for case {case_id}."
            )

        if not isinstance(result["reason"], str):
            raise ValueError(
                f"Invalid reason for case {case_id}."
            )

    return checkpoint


# --------------------------------------------------
# 8. REQUIREMENT VALIDATION
# --------------------------------------------------

def validate_requirement_results(test, result):

    errors = []

    actual = result["requirement_results"]
    expected = test["expected_requirements"]

    if not isinstance(actual, list):
        return [
            "Requirement results must be a list."
        ]

    if len(actual) != len(expected):

        return [
            "Incorrect number of requirement results."
        ]

    for index, item in enumerate(actual):

        expected_index = index + 1
        expected_value = expected[index]

        if not isinstance(item, dict):

            errors.append(
                f"Requirement {expected_index}: invalid result structure."
            )

            continue

        if item.get("requirement_index") != expected_index:

            errors.append(
                f"Requirement {expected_index}: incorrect index."
            )

        if item.get("demonstrated") is not expected_value:

            errors.append(
                f"Requirement {expected_index}: "
                f"expected {expected_value}, "
                f"received {item.get('demonstrated')}."
            )

        quote = item.get("evidence_quote")

        if not isinstance(quote, str):

            errors.append(
                f"Requirement {expected_index}: invalid evidence quotation."
            )

            continue

        if expected_value:

            if not quote or quote not in test["answer"]:

                errors.append(
                    f"Requirement {expected_index}: "
                    "missing or invalid evidence quotation."
                )

            anchor = test["quote_anchors"][index]

            if (
                anchor
                and quote
                and anchor.lower() not in quote.lower()
            ):

                errors.append(
                    f"Requirement {expected_index}: "
                    "expected evidence anchor missing."
                )

        elif quote != "":

            errors.append(
                f"Requirement {expected_index}: "
                "unexpected evidence quotation."
            )

    return errors


# --------------------------------------------------
# 9. EXCLUSION VALIDATION
# --------------------------------------------------

def validate_exclusion_results(test, result):

    errors = []

    actual = result["exclusion_results"]
    expected = test["expected_exclusions"]

    if not isinstance(actual, list):
        return [
            "Exclusion results must be a list."
        ]

    if len(actual) != len(expected):

        return [
            "Incorrect number of exclusion results."
        ]

    for index, item in enumerate(actual):

        expected_index = index + 1
        expected_value = expected[index]

        if not isinstance(item, dict):

            errors.append(
                f"Exclusion {expected_index}: invalid result structure."
            )

            continue

        if item.get("exclusion_index") != expected_index:

            errors.append(
                f"Exclusion {expected_index}: incorrect index."
            )

        if item.get("applies") is not expected_value:

            errors.append(
                f"Exclusion {expected_index}: "
                f"expected {expected_value}, "
                f"received {item.get('applies')}."
            )

        quote = item.get("evidence_quote")

        if not isinstance(quote, str):

            errors.append(
                f"Exclusion {expected_index}: invalid evidence quotation."
            )

            continue

        if expected_value:

            if not quote or quote not in test["answer"]:

                errors.append(
                    f"Exclusion {expected_index}: "
                    "missing or invalid evidence quotation."
                )

            anchor = test["exclusion_anchor"]

            if (
                anchor
                and quote
                and anchor.lower() not in quote.lower()
            ):

                errors.append(
                    "Expected misconception evidence missing."
                )

        elif quote != "":

            errors.append(
                f"Exclusion {expected_index}: "
                "unexpected evidence quotation."
            )

    return errors


# --------------------------------------------------
# 10. COMPLETE RESULT VALIDATION
# --------------------------------------------------

def validate_complete_result(test, result):

    errors = []

    errors.extend(
        validate_requirement_results(test, result)
    )

    errors.extend(
        validate_exclusion_results(test, result)
    )

    expected_demonstrated = test["expected_demonstrated"]

    if result["demonstrated"] is not expected_demonstrated:

        errors.append(
            "Final demonstrated decision is incorrect."
        )

    expected_marks = (
        100 if expected_demonstrated else 0
    )

    if result["awarded_marks"] != expected_marks:

        errors.append(
            f"Expected {expected_marks} marks, "
            f"received {result['awarded_marks']}."
        )

    return errors


# --------------------------------------------------
# 11. RUN ONE TEST CASE
# --------------------------------------------------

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

    return {
        "case_id": test["id"],
        "name": test["name"],
        "status": "completed",
        "passed": len(errors) == 0,
        "errors": errors,

        "expected_requirements": test["expected_requirements"],
        "expected_exclusions": test["expected_exclusions"],
        "expected_demonstrated": test["expected_demonstrated"],

        "actual_demonstrated": result["demonstrated"],
        "actual_awarded_marks": result["awarded_marks"],

        "requirement_results": result["requirement_results"],
        "exclusion_results": result["exclusion_results"],

        "reason": result["reason"]
    }


# --------------------------------------------------
# 12. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 70)
    print("WORKMATE AI - V6 SEMANTIC BENCHMARK V3")
    print("=" * 70)

    print("Model:", evaluator.MODEL_NAME)
    print("Test cases:", len(TEST_CASES))
    print("Database modifications: DISABLED")
    print("Checkpoint:", CHECKPOINT_FILE)

    checkpoint = load_checkpoint()

    completed_results = checkpoint["results"]

    pending_cases = [
        test
        for test in TEST_CASES
        if (
            test["id"] not in completed_results
            or completed_results[test["id"]].get("status") != "completed"
        )
    ]

    print(
        "\nPreviously completed cases:",
        len(TEST_CASES) - len(pending_cases)
    )

    print(
        "Cases requiring API evaluation:",
        len(pending_cases)
    )

    if not pending_cases:

        print(
            "\nAll cases already have completed results."
        )

    else:

        api_key = evaluator.get_api_key()

        original_retry_count = evaluator.MAX_CRITERION_RETRIES

        evaluator.MAX_CRITERION_RETRIES = 0

        try:

            with OpenRouter(api_key=api_key) as client:

                for test in pending_cases:

                    print("\n" + "=" * 70)

                    print(
                        f"CASE {test['id']}: {test['name']}"
                    )

                    print("=" * 70)

                    print("\nEmployee answer:")
                    print(test["answer"])

                    try:

                        case_result = run_test_case(
                            client,
                            test
                        )

                        checkpoint["results"][test["id"]] = (
                            case_result
                        )

                        print(
                            "\nCASE STATUS:",
                            "PASS" if case_result["passed"] else "FAIL"
                        )

                        for error in case_result["errors"]:

                            print("-", error)

                    except Exception as error:

                        checkpoint["results"][test["id"]] = {
                            "case_id": test["id"],
                            "name": test["name"],
                            "status": "error",
                            "passed": False,
                            "error_type": type(error).__name__,
                            "error": str(error)
                        }

                        print(
                            "\nEVALUATION ERROR:",
                            type(error).__name__,
                            str(error)
                        )

                    save_checkpoint(checkpoint)

                    print("\nCheckpoint saved.")

        finally:

            evaluator.MAX_CRITERION_RETRIES = original_retry_count

    # --------------------------------------------------
    # 13. FINAL SUMMARY
    # --------------------------------------------------

    print("\n\n" + "=" * 70)
    print("V6 SEMANTIC BENCHMARK V3 SUMMARY")
    print("=" * 70)

    passed = 0
    failed = 0
    errors = 0
    incomplete = 0

    for test in TEST_CASES:

        item = checkpoint["results"].get(test["id"])

        if item is None:

            status = "NOT RUN"
            incomplete += 1

        elif item.get("status") != "completed":

            status = "ERROR"
            errors += 1

        elif item.get("passed"):

            status = "PASS"
            passed += 1

        else:

            status = "FAIL"
            failed += 1

        print(
            f"{test['id']} - {test['name']}: {status}"
        )

    print("\nTOTAL CASES:", len(TEST_CASES))
    print("PASSED:", passed)
    print("FAILED:", failed)
    print("ERRORS:", errors)
    print("NOT RUN:", incomplete)

    completed = passed + failed

    if completed:

        print(
            "COMPLETED-CASE ACCURACY:",
            f"{passed / completed * 100:.2f}%"
        )

    print("\nCHECKPOINT:", CHECKPOINT_FILE)
    print("DATABASE RECORDS MODIFIED: NO")
    print("=" * 70)


if __name__ == "__main__":
    main()
