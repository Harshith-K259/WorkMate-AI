
import os
import json
import re
import subprocess
import sys
from pathlib import Path


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = (
    PROJECT_ROOT / "evaluation" / "end_to_end_questions.json"
)

CHATBOT_FILE = (
    PROJECT_ROOT / "src" / "llm" / "chat_with_handbook.py"
)

EVALUATION_PREFIX = "WORKMATE_EVAL_JSON:"

VALID_STATUSES = {
    "ok",
    "no_relevant_evidence",
    "llm_error"
}


# ------------------------------------------------------------
# LOAD QUESTIONS
# ------------------------------------------------------------

def load_questions():

    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Questions file not found: {QUESTIONS_FILE}"
        )

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        questions = data.get("questions", [])
    else:
        questions = data

    if not isinstance(questions, list) or not questions:
        raise ValueError("No valid evaluation questions found.")

    for index, question in enumerate(questions):

        if not isinstance(question, dict):
            raise ValueError(
                f"Question {index + 1} must be a JSON object."
            )

        if not isinstance(question.get("question"), str):
            raise ValueError(
                f"Question {index + 1} has no valid question text."
            )

        if "answerable" not in question and (
            "expected_answerable" not in question
        ):
            raise ValueError(
                f"Question {index + 1} is missing expected answerability."
            )

    return questions


# ------------------------------------------------------------
# RUN CHATBOT
# ------------------------------------------------------------

def run_chatbot(questions):

    if not CHATBOT_FILE.exists():
        raise FileNotFoundError(
            f"Chatbot file not found: {CHATBOT_FILE}"
        )

    chatbot_input = "\n".join(
        question["question"] for question in questions
    )

    chatbot_input += "\nexit\n"

    child_env = os.environ.copy()

    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["WORKMATE_EVAL_MODE"] = "1"

    print("Running WorkMate AI chatbot...")
    print("Waiting for responses from the LLM...\n")

    try:

        result = subprocess.run(
            [sys.executable, str(CHATBOT_FILE)],
            input=chatbot_input,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
            cwd=PROJECT_ROOT,
            timeout=600
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            "Chatbot evaluation timed out. "
            "No metrics will be calculated."
        )

    if result.returncode != 0:

        raise RuntimeError(
            "Chatbot exited with an error.\n\n"
            + result.stderr[-5000:]
        )

    output = result.stdout

    api_error_patterns = [
        "TooManyRequests",
        "Rate limit exceeded",
        "Error code: 429",
        "AuthenticationError",
        "Error code: 401",
        "InternalServerError",
        "Error code: 500",
        "APIConnectionError",
        "Connection error"
    ]

    for pattern in api_error_patterns:

        if pattern.lower() in output.lower():

            raise RuntimeError(
                f"API error detected: {pattern}. "
                "Metrics will not be calculated."
            )

    return output


# ------------------------------------------------------------
# EXTRACT STRUCTURED EVALUATION RESULTS
# ------------------------------------------------------------

def extract_evaluation_results(output):

    results = []

    required_fields = {
        "status",
        "answerable",
        "answer",
        "reason",
        "source_pages"
    }

    for line_number, line in enumerate(
        output.splitlines(), start=1
    ):

        line = line.strip()

        if not line.startswith(EVALUATION_PREFIX):
            continue

        json_text = line[len(EVALUATION_PREFIX):].strip()

        try:
            record = json.loads(json_text)

        except json.JSONDecodeError as error:

            raise ValueError(
                f"Invalid JSON on output line {line_number}: {error}"
            )

        if not isinstance(record, dict):
            raise ValueError(
                "Evaluation record must be a JSON object."
            )

        missing_fields = required_fields - set(record.keys())

        if missing_fields:
            raise ValueError(
                f"Missing evaluation fields: {missing_fields}"
            )

        status = record["status"]
        answerable = record["answerable"]

        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid evaluation status: {status}"
            )

        if not isinstance(record["answer"], str):
            raise ValueError("Answer must be a string.")

        if not isinstance(record["reason"], str):
            raise ValueError("Reason must be a string.")

        if not isinstance(record["source_pages"], list):
            raise ValueError("Source pages must be a list.")

        for page in record["source_pages"]:

            if type(page) is not int or page < 1:
                raise ValueError(
                    f"Invalid source page: {page}"
                )

        if status == "ok" and type(answerable) is not bool:
            raise ValueError(
                "An ok record must have a Boolean answerable value."
            )

        if (
            status == "no_relevant_evidence"
            and answerable is not False
        ):
            raise ValueError(
                "No-relevant-evidence must have answerable=False."
            )

        if status == "llm_error" and answerable is not None:
            raise ValueError(
                "LLM-error records must have answerable=None."
            )

        results.append(record)

    return results


# ------------------------------------------------------------
# TEXT NORMALIZATION
# ------------------------------------------------------------

def normalize_text(text):

    text = str(text).lower()

    text = text.replace(
        "per calendar year",
        "per year"
    )

    text = re.sub(
        r"[^\w\s]",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ------------------------------------------------------------
# FACT COVERAGE
# ------------------------------------------------------------

def check_fact_coverage(answer, expected_facts):

    if not expected_facts:
        return None, 0, 0

    normalized_answer = normalize_text(answer)
    answer_tokens = normalized_answer.split()

    matched = 0

    # Maximum number of extra words allowed between
    # consecutive expected fact words.
    MAX_GAP = 2

    for fact in expected_facts:

        normalized_fact = normalize_text(fact)
        fact_tokens = normalized_fact.split()

        if not fact_tokens:
            continue

        fact_found = False

        # Search for the first expected word anywhere
        # in the generated answer.
        for start in range(len(answer_tokens)):

            if answer_tokens[start] != fact_tokens[0]:
                continue

            current_position = start
            all_tokens_found = True

            # Match the remaining expected words in order.
            for expected_token in fact_tokens[1:]:

                next_position = None

                search_end = min(
                    len(answer_tokens),
                    current_position + MAX_GAP + 2
                )

                for position in range(
                    current_position + 1,
                    search_end
                ):

                    if answer_tokens[position] == expected_token:
                        next_position = position
                        break

                if next_position is None:

                    all_tokens_found = False
                    break

                current_position = next_position

            if all_tokens_found:

                fact_found = True
                break

        if fact_found:
            matched += 1

    total = len(expected_facts)

    return matched == total, matched, total


# ------------------------------------------------------------
# SOURCE PAGE RETRIEVAL CHECK
# ------------------------------------------------------------

def check_source_pages(actual_pages, expected_pages):

    if not expected_pages:
        return None

    actual_pages = set(actual_pages)
    expected_pages = set(expected_pages)

    return expected_pages.issubset(actual_pages)


# ------------------------------------------------------------
# MAIN EVALUATION
# ------------------------------------------------------------

def main():

    print("Running WorkMate AI end-to-end evaluation...")

    questions = load_questions()

    expected_count = len(questions)

    print(f"Questions to evaluate: {expected_count}")
    print("The chatbot will answer each test question.")
    print("This may take a few minutes.\n")

    output = run_chatbot(questions)

    results = extract_evaluation_results(output)

    captured_count = len(results)

    # --------------------------------------------------------
    # RESPONSE COMPLETENESS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("RESPONSE COMPLETENESS CHECK")
    print("=" * 60)

    print(f"Expected responses: {expected_count}")
    print(f"Captured responses: {captured_count}")

    if captured_count != expected_count:

        print("\nINCOMPLETE EVALUATION")

        print(
            f"Expected {expected_count} records, "
            f"but received {captured_count}."
        )

        print("Metrics will NOT be calculated.")

        sys.exit(1)

    print("\nAll structured responses captured successfully.")

    # --------------------------------------------------------
    # SCORE INITIALIZATION
    # --------------------------------------------------------

    answerability_correct = 0
    answerability_total = 0

    fact_matched_total = 0
    fact_expected_total = 0

    source_correct = 0
    source_total = 0

    llm_error_count = 0

    # --------------------------------------------------------
    # DETAILED RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DETAILED EVALUATION RESULTS")
    print("=" * 60)

    for index, question_data in enumerate(questions):

        record = results[index]

        question = question_data["question"]

        answer = record["answer"]
        status = record["status"]

        predicted_answerable = record["answerable"]

        actual_pages = record["source_pages"]

        expected_answerable = question_data.get(
            "answerable",
            question_data.get("expected_answerable", True)
        )

        expected_facts = question_data.get(
            "expected_facts",
            question_data.get("facts", [])
        )

        expected_pages = question_data.get(
            "expected_pages",
            question_data.get("source_pages", [])
        )

        print(f"\nQuestion {index + 1}: {question}")
        print("-" * 60)

        print(f"Status: {status}")
        print(f"Answer: {answer}")
        print(f"Retrieved pages: {actual_pages}")

        # ----------------------------------------------------
        # LLM ERROR HANDLING
        # ----------------------------------------------------

        if status == "llm_error":

            llm_error_count += 1

            print("Answerability: NOT EVALUATED")
            print(f"Reason: {record['reason']}")
            print("Fact coverage: NOT EVALUATED")
            print("Source-page evaluation: NOT EVALUATED")

            continue

        # ----------------------------------------------------
        # ANSWERABILITY
        # ----------------------------------------------------

        answerability_ok = (
            predicted_answerable == expected_answerable
        )

        answerability_total += 1

        if answerability_ok:
            answerability_correct += 1

        print(
            "Answerability:",
            "PASS" if answerability_ok else "FAIL"
        )

        print(f"Expected: {expected_answerable}")
        print(f"Predicted: {predicted_answerable}")

        # ----------------------------------------------------
        # FACT COVERAGE
        # ----------------------------------------------------

        if predicted_answerable:

            fact_result, fact_matched, fact_total = (
                check_fact_coverage(
                    answer,
                    expected_facts
                )
            )

            if fact_total > 0:

                fact_matched_total += fact_matched
                fact_expected_total += fact_total

                print(
                    f"Lexical fact coverage: "
                    f"{fact_matched}/{fact_total}",
                    "PASS" if fact_result else "CHECK"
                )

            else:

                print("Fact coverage: NOT APPLICABLE")

        else:

            print("Fact coverage: NOT APPLICABLE")

        # ----------------------------------------------------
        # SOURCE PAGE RETRIEVAL
        # ----------------------------------------------------

        source_result = check_source_pages(
            actual_pages,
            expected_pages
        )

        if source_result is not None:

            source_total += 1

            if source_result:
                source_correct += 1

            print(
                "Expected source-page retrieval:",
                "PASS" if source_result else "FAIL"
            )

            print(f"Expected pages: {expected_pages}")
            print(f"Actual pages: {actual_pages}")

        else:

            print("Source-page evaluation: NOT APPLICABLE")

    # --------------------------------------------------------
    # FINAL METRICS
    # --------------------------------------------------------

    answerability_accuracy = (
        answerability_correct / answerability_total * 100
        if answerability_total else 0
    )

    fact_coverage = (
        fact_matched_total / fact_expected_total * 100
        if fact_expected_total else 0
    )

    source_page_rate = (
        source_correct / source_total * 100
        if source_total else 0
    )

    print("\n" + "=" * 60)
    print("FINAL EVALUATION METRICS")
    print("=" * 60)

    print(
        f"Answerability decision accuracy: "
        f"{answerability_accuracy:.2f}% "
        f"({answerability_correct}/{answerability_total})"
    )

    if fact_expected_total:

        print(
            f"Lexical fact coverage: "
            f"{fact_coverage:.2f}% "
            f"({fact_matched_total}/{fact_expected_total})"
        )

    if source_total:

        print(
            f"Expected source-page retrieval rate: "
            f"{source_page_rate:.2f}% "
            f"({source_correct}/{source_total})"
        )

    print(f"LLM errors: {llm_error_count}")

    print(
        f"Successfully evaluated questions: "
        f"{answerability_total}/{expected_count}"
    )

    print("\nEvaluation completed.")


# ------------------------------------------------------------
# ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":

    try:
        main()

    except (ValueError, FileNotFoundError, RuntimeError) as error:

        print("\nEVALUATION FAILED")
        print(error)
        print("Metrics were not calculated.")

        sys.exit(1)
