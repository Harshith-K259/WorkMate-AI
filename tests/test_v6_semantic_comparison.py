
# --------------------------------------------------
# WORKMATE AI - V6 SEMANTIC COMPARISON TEST
# --------------------------------------------------

# STEP 1: FIX PYTHON PROJECT IMPORT PATH

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# STEP 2: IMPORT REQUIRED MODULES

import json

from openrouter import OpenRouter

from src.learning.practice_evaluator import (
    get_api_key,
    generate_single_criterion_evaluation
)


# --------------------------------------------------
# STEP 3: CONTROLLED V6 CRITERION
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
# STEP 4: TEST CASES
# --------------------------------------------------

TEST_CASES = [

    {
        "name": "A - ML explanation only",

        "answer": (
            "Machine learning learns patterns from data "
            "and improves through experience."
        ),

        "expected": False
    },

    {
        "name": "B - Traditional programming only",

        "answer": (
            "Traditional programming uses instructions "
            "and rules explicitly written by developers."
        ),

        "expected": False
    },

    {
        "name": "C - Correct comparison",

        "answer": (
            "Machine learning learns patterns from training "
            "data, whereas traditional programming follows "
            "rules explicitly written by developers."
        ),

        "expected": True
    },

    {
        "name": "D - Incorrect equivalence",

        "answer": (
            "Machine learning and traditional programming "
            "are exactly the same because developers manually "
            "write all the rules in both approaches."
        ),

        "expected": False
    }
]


# --------------------------------------------------
# STEP 5: BUILD IN-MEMORY ATTEMPT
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
# STEP 6: DISPLAY RESULT
# --------------------------------------------------

def display_result(test, result):

    print("\nEXPECTED:", test["expected"])

    print(
        "ACTUAL:",
        result["demonstrated"]
    )

    print(
        "AWARDED MARKS:",
        result["awarded_marks"]
    )

    print(
        "ALL REQUIREMENTS MET:",
        result["all_requirements_met"]
    )

    print(
        "ANY EXCLUSION APPLIES:",
        result["any_exclusion_applies"]
    )

    print("\nREQUIREMENT RESULTS:")

    for item in result["requirement_results"]:

        print(
            json.dumps(
                item,
                indent=2
            )
        )

    print("\nEXCLUSION RESULTS:")

    for item in result["exclusion_results"]:

        print(
            json.dumps(
                item,
                indent=2
            )
        )

    print("\nREASON:")

    print(result["reason"])


# --------------------------------------------------
# STEP 7: MAIN TEST EXECUTION
# --------------------------------------------------

def main():

    print("=" * 70)

    print(
        "WORKMATE AI - V6 SEMANTIC COMPARISON EVALUATION"
    )

    print("=" * 70)

    print("\nProject root:", PROJECT_ROOT)

    print("Database modification: DISABLED")

    print("Test cases:", len(TEST_CASES))

    print("\nInitializing OpenRouter client...")

    api_key = get_api_key()

    results = []

    with OpenRouter(api_key=api_key) as client:

        for index, test in enumerate(
            TEST_CASES,
            start=1
        ):

            print("\n" + "=" * 70)

            print(
                f"TEST {index}/{len(TEST_CASES)}: "
                f"{test['name']}"
            )

            print("=" * 70)

            print("\nEMPLOYEE ANSWER:")

            print(test["answer"])

            attempt = build_attempt(
                test["answer"]
            )

            try:

                result = generate_single_criterion_evaluation(
                    client=client,
                    attempt=attempt,
                    criterion=CRITERION
                )

                actual = result["demonstrated"]

                expected = test["expected"]

                passed = actual == expected

                display_result(
                    test,
                    result
                )

                results.append({

                    "name": test["name"],

                    "expected": expected,

                    "actual": actual,

                    "passed": passed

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

                    "expected": test["expected"],

                    "actual": None,

                    "passed": False,

                    "error": str(error)

                })


    # --------------------------------------------------
    # STEP 8: FINAL SUMMARY
    # --------------------------------------------------

    print("\n\n")

    print("=" * 70)

    print("FINAL V6 SEMANTIC TEST SUMMARY")

    print("=" * 70)

    passed_count = sum(
        1
        for item in results
        if item["passed"]
    )

    failed_count = len(results) - passed_count

    for item in results:

        status = (
            "PASS"
            if item["passed"]
            else "FAIL"
        )

        print(
            f"{item['name']}: {status}"
        )

    print("\nTOTAL TESTS:", len(results))

    print("PASSED:", passed_count)

    print("FAILED:", failed_count)

    if results and failed_count == 0:

        print(
            "\nALL FOUR SEMANTIC TESTS PASSED."
        )

    else:

        print(
            "\nSOME TESTS FAILED. "
            "Inspect the individual results."
        )

    print("\nDATABASE RECORDS MODIFIED: NO")

    print("=" * 70)


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    main()
