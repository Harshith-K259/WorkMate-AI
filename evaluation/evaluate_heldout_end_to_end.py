
import os
import sys
import json
import subprocess
import threading

from pathlib import Path
from datetime import datetime


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

CHATBOT_PATH = (
    BASE_DIR / "src" / "llm" / "chat_with_handbook.py"
)

QUESTIONS_PATH = (
    BASE_DIR / "evaluation" / "heldout_retrieval_questions.json"
)

GROUND_TRUTH_PATH = (
    BASE_DIR / "evaluation" / "heldout_retrieval_ground_truth.json"
)

RESULTS_PATH = (
    BASE_DIR / "evaluation" / "heldout_end_to_end_results.json"
)


# --------------------------------------------------
# LOAD JSON DATA
# --------------------------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_records(data):

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        for key in ["questions", "evaluations", "data"]:

            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError("Unexpected JSON dataset structure.")


questions = get_records(load_json(QUESTIONS_PATH))

ground_truth = get_records(load_json(GROUND_TRUTH_PATH))


truth_by_question = {
    item["question"].strip(): item
    for item in ground_truth
}


test_questions = []

for item in questions:

    question = item["question"].strip()

    if question not in truth_by_question:

        raise ValueError(
            f"Missing ground truth for question: {question}"
        )

    truth = truth_by_question[question]

    expected = truth.get(
        "should_retrieve",
        truth.get("answerable")
    )

    if not isinstance(expected, bool):

        raise ValueError(
            f"Invalid expected answerability for: {question}"
        )

    test_questions.append({
        "question": question,
        "expected_answerable": expected
    })


if len(test_questions) != len(ground_truth):

    raise ValueError(
        "Question and ground-truth dataset sizes do not match."
    )


# --------------------------------------------------
# PREPARE CHATBOT ENVIRONMENT
# --------------------------------------------------

environment = os.environ.copy()

environment["WORKMATE_EVAL_MODE"] = "1"

environment["WORKMATE_DISABLE_FAITHFULNESS_LOG"] = "1"


# --------------------------------------------------
# START EVALUATION
# --------------------------------------------------

print("\nWORKMATE AI - HELD-OUT END-TO-END EVALUATION")

print("=" * 75)

print("Total questions:", len(test_questions))

print(
    "Expected answerable:",
    sum(q["expected_answerable"] for q in test_questions)
)

print(
    "Expected unanswerable:",
    sum(not q["expected_answerable"] for q in test_questions)
)

print("\nStarting the actual chatbot evaluation...\n", flush=True)


# Prepare all questions for the chatbot.

input_text = "\n".join(
    [item["question"] for item in test_questions] + ["exit", ""]
)


# --------------------------------------------------
# RUN CHATBOT WITH LIVE OUTPUT
# --------------------------------------------------

process = subprocess.Popen(
    [sys.executable, "-u", str(CHATBOT_PATH)],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
    cwd=str(BASE_DIR),
    env=environment,
    bufsize=1
)


captured_lines = []


def stream_output():

    for line in process.stdout:

        captured_lines.append(line)

        print(line, end="", flush=True)


reader = threading.Thread(
    target=stream_output,
    daemon=True
)

reader.start()


try:

    process.stdin.write(input_text)

    process.stdin.flush()

    process.stdin.close()

    process.wait(timeout=1200)


except subprocess.TimeoutExpired:

    print("\nEvaluation exceeded the 20-minute timeout.")

    process.kill()

    process.wait()

    raise RuntimeError(
        "Held-out end-to-end evaluation timed out."
    )


finally:

    reader.join()

    if process.stdout:
        process.stdout.close()


captured_output = "".join(captured_lines)


# --------------------------------------------------
# PARSE STRUCTURED CHATBOT RESULTS
# --------------------------------------------------

marker = "WORKMATE_EVAL_JSON:"

actual_results = []


for line in captured_output.splitlines():

    if marker not in line:
        continue

    raw_json = line.split(marker, 1)[1].strip()

    try:

        record = json.loads(raw_json)

        actual_results.append(record)

    except json.JSONDecodeError:

        print("\nWarning: Could not parse an evaluation record.")

        print(raw_json)


# --------------------------------------------------
# CHECK CHATBOT EXECUTION
# --------------------------------------------------

if process.returncode != 0:

    print("\nChatbot process returned an error.")

    print(captured_output[-5000:])

    raise RuntimeError(
        "End-to-end chatbot execution failed."
    )


if len(actual_results) != len(test_questions):

    print("\nExpected result records:", len(test_questions))

    print("Received result records:", len(actual_results))

    print("\nLast chatbot output:")

    print(captured_output[-10000:])

    raise RuntimeError(
        "The chatbot did not emit exactly one result per question."
    )


# --------------------------------------------------
# MATCH EXPECTED AND ACTUAL RESULTS
# --------------------------------------------------

results = []


for expected, actual in zip(test_questions, actual_results):

    results.append({

        "question": expected["question"],

        "expected_answerable": expected["expected_answerable"],

        "predicted_answerable": actual.get("answerable"),

        "status": actual.get("status", "unknown"),

        "answer": actual.get("answer", ""),

        "reason": actual.get("reason", ""),

        "source_pages": actual.get("source_pages", [])

    })


# --------------------------------------------------
# CALCULATE ANSWERABILITY METRICS
# --------------------------------------------------

tp = 0
tn = 0
fp = 0
fn = 0
errors = 0


for item in results:

    expected = item["expected_answerable"]

    predicted = item["predicted_answerable"]

    if (
        item["status"] == "llm_error"
        or not isinstance(predicted, bool)
    ):

        errors += 1

        continue

    if expected and predicted:

        tp += 1

    elif not expected and not predicted:

        tn += 1

    elif not expected and predicted:

        fp += 1

    elif expected and not predicted:

        fn += 1


completed = tp + tn + fp + fn


accuracy = (
    (tp + tn) / completed
    if completed else 0
)


answerable_recall = (
    tp / (tp + fn)
    if (tp + fn) else 0
)


unanswerable_rejection_rate = (
    tn / (tn + fp)
    if (tn + fp) else 0
)


false_acceptance_rate = (
    fp / (fp + tn)
    if (fp + tn) else 0
)


false_rejection_rate = (
    fn / (fn + tp)
    if (fn + tp) else 0
)


# --------------------------------------------------
# PRINT INDIVIDUAL RESULTS
# --------------------------------------------------

print("\n\nINDIVIDUAL QUESTION RESULTS")

print("=" * 75)


for index, item in enumerate(results, start=1):

    print(f"\n{index}. {item['question']}")

    print("Expected:", item["expected_answerable"])

    print("Predicted:", item["predicted_answerable"])

    print("Status:", item["status"])

    print("Source pages:", item["source_pages"])

    print("Answer:", item["answer"][:500])

    if (
        item["expected_answerable"]
        != item["predicted_answerable"]
    ):

        print("RESULT: MISMATCH")


# --------------------------------------------------
# PRINT FINAL METRICS
# --------------------------------------------------

print("\n\nFINAL END-TO-END ANSWERABILITY RESULTS")

print("=" * 75)

print("Total questions:", len(results))

print("Successfully evaluated:", completed)

print("LLM errors:", errors)

print("True accepts:", tp)

print("True rejections:", tn)

print("False accepts:", fp)

print("False rejections:", fn)

print(f"Decision accuracy: {accuracy:.2%}")

print(f"Answerable recall: {answerable_recall:.2%}")

print(
    f"Unanswerable rejection rate: "
    f"{unanswerable_rejection_rate:.2%}"
)

print(f"False acceptance rate: {false_acceptance_rate:.2%}")

print(f"False rejection rate: {false_rejection_rate:.2%}")


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output = {

    "evaluation_type": "held_out_end_to_end",

    "timestamp": datetime.now().isoformat(),

    "total_questions": len(results),

    "successfully_evaluated": completed,

    "llm_errors": errors,

    "metrics": {

        "true_accepts": tp,

        "true_rejections": tn,

        "false_accepts": fp,

        "false_rejections": fn,

        "accuracy": accuracy,

        "answerable_recall": answerable_recall,

        "unanswerable_rejection_rate": unanswerable_rejection_rate,

        "false_acceptance_rate": false_acceptance_rate,

        "false_rejection_rate": false_rejection_rate

    },

    "results": results,

    "limitations": [

        "Evaluation uses one fictional sample employee handbook.",

        "Only 15 held-out questions are tested.",

        "LLM responses may vary between runs.",

        "Results depend on the OpenRouter model available during evaluation."

    ]

}


with open(
    RESULTS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        output,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\nResults saved to:")

print(RESULTS_PATH)

print("\nHeld-out end-to-end evaluation completed.")
