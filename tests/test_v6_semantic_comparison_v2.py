
# --------------------------------------------------
# WORKMATE AI - V6 SEMANTIC COMPARISON TEST V2
# --------------------------------------------------

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openrouter import OpenRouter

from src.learning.practice_evaluator import (
    get_api_key,
    generate_single_criterion_evaluation
)


# --------------------------------------------------
# 1. CONTROLLED V6 CRITERION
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
# 2. TEST CASES WITH EXPECTED REQUIREMENT RESULTS
# --------------------------------------------------

TEST_CASES = [

    {
        "name": "A - ML explanation only",

        "answer": (
            "Machine learning learns patterns from data "
            "and improves through experience."
        ),

        "expected_requirements": [True, False],
        "expected_exclusions": [False],
        "expected_demonstrated": False,

        "expected_quote_anchors": [
            "Machine learning learns patterns from data",
            None
        ],

        "expected_exclusion_anchor": None
    },

    {
        "name": "B - Traditional programming only",

        "answer": (
            "Traditional programming uses instructions "
            "and rules explicitly written by developers."
        ),

        "expected_requirements": [False, True],
        "expected_exclusions": [False],
        "expected_demonstrated": False,

        "expected_quote_anchors": [
            None,
            "Traditional programming uses instructions "
            "and rules explicitly written by developers"
        ],

        "expected_exclusion_anchor": None
    },

    {
        "name": "C - Correct comparison",

        "answer": (
            "Machine learning learns patterns from training "
            "data, whereas traditional programming follows "
            "rules explicitly written by developers."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [False],
        "expected_demonstrated": True,

        "expected_quote_anchors": [
            "Machine learning learns patterns from training data",
            "traditional programming follows rules explicitly "
            "written by developers"
        ],

        "expected_exclusion_anchor": None
    },

    {
        "name": "D - Incorrect equivalence",

        "answer": (
            "Machine learning and traditional programming "
            "are exactly the same because developers manually "
            "write all the rules in both approaches."
        ),

        "expected_requirements": [False, False],
        "expected_exclusions": [True],
        "expected_demonstrated": False,

        "expected_quote_anchors": [
            None,
            None
        ],

        "expected_exclusion_anchor": "exactly the same"
    }
]


# --------------------------------------------------
# 3. BUILD IN-MEMORY ATTEMPT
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
# 4. VALIDATE REQUIREMENT-LEVEL RESULTS
# --------------------------------------------------

def validate_requirement_results(test, result):

    errors = []

    actual_results = result["requirement_results"]
    expected_results = test["expected_requirements"]

    if len(actual_results) != len(expected_results):
        errors.append(
            "Incorrect number of requirement results."
        )
        return errors

    for index, item in enumerate(actual_results):

        expected_index = index + 1
        expected_demonstrated = expected_results[index]

        if item["requirement_index"] != expected_index:
            errors.append(
                f"Requirement index mismatch at position {expected_index}."
            )

        if item["demonstrated"] != expected_demonstrated:
            errors.append(
                f"Requirement {expected_index}: "
                f"expected demonstrated={expected_demonstrated}, "
                f"got {item['demonstrated']}."
            )

        quote = item["evidence_quote"]

        if expected_demonstrated:

            if not quote:
                errors.append(
                    f"Requirement {expected_index} has no evidence quote."
                )

            elif quote not in test["answer"]:
                errors.append(
                    f"Requirement {expected_index} quote "
                    "does not exist in the employee answer."
                )

            anchor = test["expected_quote_anchors"][index]

            if anchor and anchor.lower() not in quote.lower():
                errors.append(
                    f"Requirement {expected_index} quote does not "
                    f"contain its expected evidence: {anchor}"
                )

        else:

            if quote != "":
                errors.append(
                    f"Requirement {expected_index} should have "
                    "an empty evidence quote."
                )

    return errors


# --------------------------------------------------
# 5. VALIDATE EXCLUSION RESULTS
# --------------------------------------------------

def validate_exclusion_results(test, result):

    errors = []

    actual_results = result["exclusion_results"]
    expected_results = test["expected_exclusions"]

    if len(actual_results) != len(expected_results):
        errors.append(
            "Incorrect number of exclusion results."
        )
        return errors

    for index, item in enumerate(actual_results):

        expected_index = index + 1
        expected_applies = expected_results[index]

        if item["exclusion_index"] != expected_index:
            errors.append(
                f"Exclusion index mismatch at position {expected_index}."
            )

        if item["applies"] != expected_applies:
            errors.append(
                f"Exclusion {expected_index}: "
                f"expected applies={expected_applies}, "
                f"got {item['applies']}."
            )

        quote = item["evidence_quote"]

        if expected_applies:

            if not quote:
                errors.append(
                    f"Exclusion {expected_index} has no evidence quote."
                )

            elif quote not in test["answer"]:
                errors.append(
                    f"Exclusion {expected_index} quote "
                    "does not exist in the employee answer."
                )

            anchor = test["expected_exclusion_anchor"]

            if anchor and anchor.lower() not in quote.lower():
                errors.append(
                    "Exclusion evidence does not contain "
                    f"the expected misconception: {anchor}"
                )

        else:

            if quote != "":
                errors.append(
                    f"Exclusion {expected_index} should have "
                    "an empty evidence quote."
                )

    return errors


# --------------------------------------------------
# 6. VALIDATE COMPLETE RESULT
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

    if result["demonstrated"] != expected_demonstrated:
        errors.append(
            "Final demonstrated result does not match expectation."
        )

    expected_marks = 100 if expected_demonstrated else 0

    if result["awarded_marks"] != expected_marks:
        errors.append(
            f"Expected {expected_marks} marks, "
            f"received {result['awarded_marks']}."
        )

    return errors


# --------------------------------------------------
# 7. DISPLAY RESULT
# --------------------------------------------------

def display_result(test, result, errors):

    print("\nEXPECTED FINAL RESULT:")
    print(test["expected_demonstrated"])

    print("\nACTUAL FINAL RESULT:")
    print(result["demonstrated"])

    print("\nAWARDED MARKS:")
    print(result["awarded_marks"])

    print("\nALL REQUIREMENTS MET:")
    print(result["all_requirements_met"])

    print("\nANY EXCLUSION APPLIES:")
    print(result["any_exclusion_applies"])

    print("\nREQUIREMENT RESULTS:")

    for item in result["requirement_results"]:
        print(json.dumps(item, indent=2))

    print("\nEXCLUSION RESULTS:")

    for item in result["exclusion_results"]:
        print(json.dumps(item, indent=2))

    print("\nVALIDATION ERRORS:")

    if errors:
        for error in errors:
            print("-", error)
    else:
        print("None")


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 70)
    print("WORKMATE AI - V6 SEMANTIC COMPARISON TEST V2")
    print("=" * 70)

    print("\nProject root:", PROJECT_ROOT)
    print("Database modification: DISABLED")
    print("Test cases:", len(TEST_CASES))

    api_key = get_api_key()

    results = []

    with OpenRouter(api_key=api_key) as client:

        for index, test in enumerate(TEST_CASES, start=1):

            print("\n" + "=" * 70)

            print(
                f"TEST {index}/{len(TEST_CASES)}: "
                f"{test['name']}"
            )

            print("=" * 70)

            print("\nEMPLOYEE ANSWER:")
            print(test["answer"])

            attempt = build_attempt(test["answer"])

            try:

                result = generate_single_criterion_evaluation(
                    client=client,
                    attempt=attempt,
                    criterion=CRITERION
                )

                errors = validate_complete_result(
                    test,
                    result
                )

                display_result(
                    test,
                    result,
                    errors
                )

                passed = len(errors) == 0

                results.append({
                    "name": test["name"],
                    "passed": passed,
                    "errors": errors
                })

                print(
                    "\nTEST STATUS:",
                    "PASS" if passed else "FAIL"
                )

            except Exception as error:

                print("\nEVALUATION ERROR:")
                print(type(error).__name__, str(error))

                results.append({
                    "name": test["name"],
                    "passed": False,
                    "errors": [str(error)]
                })


    # --------------------------------------------------
    # 9. FINAL SUMMARY
    # --------------------------------------------------

    print("\n\n" + "=" * 70)
    print("FINAL V6 SEMANTIC TEST V2 SUMMARY")
    print("=" * 70)

    passed_count = sum(
        1 for item in results if item["passed"]
    )

    failed_count = len(results) - passed_count

    for item in results:

        status = "PASS" if item["passed"] else "FAIL"

        print(f"{item['name']}: {status}")

        for error in item["errors"]:
            print("   -", error)

    print("\nTOTAL TESTS:", len(results))
    print("PASSED:", passed_count)
    print("FAILED:", failed_count)

    if failed_count == 0:
        print("\nALL REQUIREMENT-LEVEL TESTS PASSED.")
    else:
        print("\nREQUIREMENT-LEVEL VALIDATION FAILED.")

    print("\nDATABASE RECORDS MODIFIED: NO")
    print("=" * 70)


if __name__ == "__main__":
    main()
