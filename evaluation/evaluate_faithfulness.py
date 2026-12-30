
import os
import json
import re
import time
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from openrouter import OpenRouter


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR
    / "evaluation"
    / "faithfulness_benchmark.json"
)

RESULTS_PATH = (
    BASE_DIR
    / "evaluation"
    / "faithfulness_benchmark_results.json"
)


# --------------------------------------------------
# OPENROUTER CONFIGURATION
# --------------------------------------------------

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError(
        "OpenRouter API key not found in .env"
    )

MODEL_NAME = "openrouter/free"

REQUEST_DELAY = 2


# --------------------------------------------------
# LOAD FAITHFULNESS BENCHMARK
# --------------------------------------------------

with open(
    DATASET_PATH,
    "r",
    encoding="utf-8"
) as file:

    dataset = json.load(file)

evaluations = dataset.get("evaluations", [])

if not evaluations:
    raise ValueError(
        "No benchmark samples found."
    )


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------

def normalize_text(text):
    """
    Normalize text for evidence quote matching.
    """

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# --------------------------------------------------
# SAMPLE IDENTIFICATION
# --------------------------------------------------

def get_sample_id(sample):
    """
    Generate a stable fingerprint for a benchmark sample.

    Changes to question, context, answer, or expected
    verdict produce a different fingerprint.
    """

    sample_data = {
        "question": sample.get("question", ""),
        "context": sample.get("context", ""),
        "answer": sample.get("answer", ""),
        "expected_verdict": sample.get(
            "expected_verdict"
        )
    }

    serialized = json.dumps(
        sample_data,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def get_legacy_sample_key(sample):
    """
    Identify older saved results that do not contain
    a sample fingerprint.
    """

    return (
        sample.get("question"),
        sample.get("answer"),
        sample.get("expected_verdict")
    )


# --------------------------------------------------
# LLM CLAIM-LEVEL EVALUATION
# --------------------------------------------------

def evaluate_faithfulness(
    question,
    context,
    answer
):

    prompt = """
You are an expert evaluator of Retrieval-Augmented
Generation (RAG) systems.

Your task is to evaluate whether every factual claim
in a chatbot answer is supported by retrieved evidence.

Evaluate ONLY the supplied context and answer.

The question is provided to help understand the answer.


STRICT EVALUATION RULES:

1. Identify every distinct factual claim in the chatbot answer.

2. Treat one complete factual statement as one claim when its
   conditions, qualifications, restrictions, or modifiers describe
   the same underlying fact.

3. Preserve the complete meaning of a claim. Do not remove or
   separate important conditions, qualifications, numbers,
   timeframes, permissions, or negations.

4. Do not split one claim into multiple overlapping claims.

5. Split a sentence into multiple claims ONLY when it contains
   genuinely independent facts that can be evaluated separately.

6. Example:

   Answer:
   "Employees can work remotely whenever they want
   without manager approval."

   Correct:
   One claim containing the entire statement.

   Incorrect:
   Splitting it into:
   - Employees can work remotely.
   - Employees can work remotely whenever they want.
   - Employees can work remotely without manager approval.

7. A claim is supported only when the retrieved context provides
   direct evidence for its complete meaning, including its
   conditions and qualifications.

8. Do not assume missing information is true.

9. Do not invent facts or evidence.

10. A contradiction, invented number, unsupported guarantee,
    or unsupported permission is unsupported.

11. For every supported claim, provide the complete supporting
    sentence or clause copied exactly from the retrieved context.

12. Never provide tiny fragments when a complete supporting
    sentence is available.

13. Evidence quotes must contain enough information to explain
    why the complete claim is supported.

14. For unsupported claims, use an empty evidence_quote.

15. If the answer contains no factual claims, return an empty
    claims list.

16. Do not include document page labels or other metadata
    as part of a factual claim unless they are part of
    the actual chatbot answer.


Return ONLY valid JSON using this structure:

{
    "claims": [
        {
            "claim": "Employees receive 10 sick leave days.",
            "supported": true,
            "evidence_quote": "Employees receive 10 sick leave days per calendar year.",
            "explanation": "The context explicitly states the same number of days."
        }
    ]
}

Do not return total counts, scores, or verdicts.
Python will calculate those independently.

Do not include Markdown code fences or additional text.
"""

    messages = [
        {
            "role": "system",
            "content": prompt
        },
        {
            "role": "user",
            "content": (
                f"QUESTION:\n{question}\n\n"
                f"RETRIEVED CONTEXT:\n{context}\n\n"
                f"CHATBOT ANSWER:\n{answer}"
            )
        }
    ]

    with OpenRouter(api_key=api_key) as client:

        response = client.chat.send(
            model=MODEL_NAME,
            messages=messages,
            stream=False
        )

        raw_result = (
            response.choices[0].message.content
        )

    if not raw_result:

        raise ValueError(
            "Empty response from evaluator."
        )

    if not isinstance(raw_result, str):

        raise ValueError(
            "Evaluator response must be text."
        )

    raw_result = raw_result.strip()

    # --------------------------------------------------
    # REMOVE MARKDOWN CODE FENCES
    # --------------------------------------------------

    raw_result = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw_result,
        flags=re.IGNORECASE
    ).strip()

    # --------------------------------------------------
    # EXTRACT AND PARSE JSON
    # --------------------------------------------------

    json_start = raw_result.find("{")

    if json_start == -1:

        raise ValueError(
            "No JSON object found in evaluator response."
        )

    try:

        decoder = json.JSONDecoder()

        result, _ = decoder.raw_decode(
            raw_result[json_start:]
        )

    except json.JSONDecodeError as error:

        print("\nINVALID JSON RECEIVED:")
        print(raw_result)

        raise ValueError(
            f"Invalid JSON response: {error}"
        )

    if not isinstance(result, dict):

        raise ValueError(
            "Evaluator response must be a JSON object."
        )

    if not isinstance(result.get("claims"), list):

        raise ValueError(
            "Evaluator response must contain a claims list."
        )

    return result


# --------------------------------------------------
# PYTHON VALIDATION AND FAITHFULNESS SCORING
# --------------------------------------------------

def validate_and_score(
    raw_result,
    context
):

    claims = raw_result["claims"]

    validated_claims = []

    unsupported_claims = []

    normalized_context = normalize_text(context)

    for claim in claims:

        if not isinstance(claim, dict):

            raise ValueError(
                "Invalid claim structure."
            )

        claim_text = claim.get("claim")

        supported = claim.get("supported")

        evidence_quote = claim.get(
            "evidence_quote",
            ""
        )

        explanation = claim.get(
            "explanation",
            ""
        )

        # Validate claim text.
        if (
            not isinstance(claim_text, str)
            or not claim_text.strip()
        ):

            raise ValueError(
                "Claim text is missing."
            )

        # Validate support value.
        if not isinstance(supported, bool):

            raise ValueError(
                "Claim support must be true or false."
            )

        if not isinstance(evidence_quote, str):

            raise ValueError(
                "Evidence quote must be a string."
            )

        if not isinstance(explanation, str):

            raise ValueError(
                "Explanation must be a string."
            )

        normalized_quote = normalize_text(
            evidence_quote
        )

        quote_word_count = len(
            normalized_quote.split()
        )

        # --------------------------------------------------
        # VERIFY EVIDENCE QUOTE
        # --------------------------------------------------

        if supported:

            if (
                quote_word_count < 5
                or normalized_quote not in normalized_context
            ):

                supported = False

                explanation += (
                    " Python validation: the evidence quote "
                    "was too short or could not be verified "
                    "in the retrieved context."
                )

        elif evidence_quote.strip():

            # Unsupported claims should not provide
            # evidence as if they were supported.
            evidence_quote = ""

        # Store validated claim.
        validated_claim = {
            "claim": claim_text,
            "supported": supported,
            "evidence_quote": evidence_quote,
            "explanation": explanation
        }

        validated_claims.append(
            validated_claim
        )

        if not supported:

            unsupported_claims.append(
                validated_claim
            )

    # --------------------------------------------------
    # CALCULATE METRICS USING PYTHON
    # --------------------------------------------------

    total_claims = len(
        validated_claims
    )

    supported_count = sum(
        1
        for claim in validated_claims
        if claim["supported"]
    )

    unsupported_count = (
        total_claims - supported_count
    )

    if total_claims == 0:

        faithfulness_score = None

        verdict = "No factual claims"

    else:

        faithfulness_score = round(
            (
                supported_count
                / total_claims
            ) * 100,
            2
        )

        verdict = (
            "Faithful"
            if unsupported_count == 0
            else "Unfaithful"
        )

    return {
        "total_claims": total_claims,
        "supported_claims": supported_count,
        "unsupported_claim_count": unsupported_count,
        "unsupported_claims": unsupported_claims,
        "faithfulness_score": faithfulness_score,
        "verdict": verdict,
        "claims": validated_claims
    }


# --------------------------------------------------
# BENCHMARK CLASSIFICATION METRICS
# --------------------------------------------------

def calculate_benchmark_metrics(results):

    confusion_matrix = {
        "Faithful": {
            "Faithful": 0,
            "Unfaithful": 0
        },
        "Unfaithful": {
            "Faithful": 0,
            "Unfaithful": 0
        }
    }

    comparable = []

    for item in results:

        evaluation = item["evaluation"]

        expected = item.get("expected_verdict")

        predicted = evaluation["verdict"]

        if (
            expected in confusion_matrix
            and predicted in confusion_matrix[expected]
        ):

            confusion_matrix[expected][predicted] += 1

            comparable.append(
                expected == predicted
            )

    accuracy = None

    if comparable:

        accuracy = round(
            sum(comparable)
            / len(comparable)
            * 100,
            2
        )

    return {
        "evaluated_labelled_samples": len(comparable),
        "correct_predictions": sum(comparable),
        "classification_accuracy": accuracy,
        "confusion_matrix": confusion_matrix
    }


# --------------------------------------------------
# RATE LIMIT DETECTION
# --------------------------------------------------

def is_rate_limit_error(error):

    error_text = str(error).lower()

    rate_limit_indicators = [
        "rate limit",
        "free-models-per-day",
        "429",
        "too many requests",
        "quota exceeded"
    ]

    return any(
        indicator in error_text
        for indicator in rate_limit_indicators
    )


# --------------------------------------------------
# SAVE CHECKPOINT
# --------------------------------------------------

results = []

failed_samples = []


def save_checkpoint():

    scores = [
        item["evaluation"]["faithfulness_score"]
        for item in results
        if item["evaluation"]["faithfulness_score"] is not None
    ]

    average_score = None

    if scores:

        average_score = round(
            sum(scores) / len(scores),
            2
        )

    benchmark_metrics = calculate_benchmark_metrics(
        results
    )

    output = {
        "dataset": DATASET_PATH.name,
        "total_samples": len(evaluations),
        "successfully_evaluated": len(results),
        "failed_samples": failed_samples,
        "average_faithfulness_score": average_score,
        "benchmark_metrics": benchmark_metrics,
        "results": results
    }

    temporary_path = RESULTS_PATH.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Replace the previous checkpoint after
    # the new JSON file has been written.
    temporary_path.replace(RESULTS_PATH)


# --------------------------------------------------
# LOAD PREVIOUS RESULTS
# --------------------------------------------------

def load_previous_results():

    if not RESULTS_PATH.exists():

        return

    try:

        with open(
            RESULTS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            previous_output = json.load(file)

        if previous_output.get("dataset") != DATASET_PATH.name:

            print(
                "Previous results belong to a different dataset."
            )

            return

        current_ids = {
            get_sample_id(sample)
            for sample in evaluations
        }

        current_legacy_keys = {
            get_legacy_sample_key(sample)
            for sample in evaluations
        }

        saved_ids = set()

        saved_legacy_keys = set()

        for item in previous_output.get("results", []):

            if not isinstance(item, dict):
                continue

            if not isinstance(item.get("evaluation"), dict):
                continue

            sample_id = item.get("sample_id")

            legacy_key = get_legacy_sample_key(item)

            # New results use full fingerprints.
            if sample_id:

                if sample_id not in current_ids:
                    continue

                if sample_id in saved_ids:
                    continue

                saved_ids.add(sample_id)

            # Older results do not have fingerprints.
            else:

                if legacy_key not in current_legacy_keys:
                    continue

                if legacy_key in saved_legacy_keys:
                    continue

                saved_legacy_keys.add(legacy_key)

            results.append(item)

        # Preserve earlier failed samples.
        failed_samples.extend(
            previous_output.get("failed_samples", [])
        )

        print(
            "\nPrevious evaluation results loaded."
        )

        print(
            "Previously successful samples:",
            len(results)
        )

        print(
            "Previously failed samples:",
            len(failed_samples)
        )

    except (json.JSONDecodeError, OSError) as error:

        print(
            "Could not load previous results:",
            error
        )


# --------------------------------------------------
# RUN FAITHFULNESS EVALUATION
# --------------------------------------------------

print(
    "\nWorkMate AI - Claim-Level Faithfulness Evaluation"
)

print(
    "Dataset:",
    DATASET_PATH.name
)

print(
    "Total samples:",
    len(evaluations)
)


# Load previous successful results.
load_previous_results()


completed_ids = {
    item.get("sample_id")
    for item in results
    if item.get("sample_id")
}

# Support old results without sample IDs.
completed_legacy_keys = {
    get_legacy_sample_key(item)
    for item in results
    if not item.get("sample_id")
}


# --------------------------------------------------
# EVALUATE INCOMPLETE SAMPLES
# --------------------------------------------------

rate_limit_reached = False

for index, sample in enumerate(
    evaluations,
    start=1
):

    sample_id = get_sample_id(sample)

    legacy_key = get_legacy_sample_key(sample)

    # Skip previously completed samples.
    if (
        sample_id in completed_ids
        or legacy_key in completed_legacy_keys
    ):

        print(
            f"\nSkipping sample {index}: "
            "already evaluated successfully."
        )

        continue

    print(
        f"\nEvaluating sample {index}/{len(evaluations)}..."
    )

    try:

        raw_result = evaluate_faithfulness(
            sample["question"],
            sample["context"],
            sample["answer"]
        )

        evaluation = validate_and_score(
            raw_result,
            sample["context"]
        )

        result_item = {
            "sample_id": sample_id,
            "question": sample["question"],
            "answer": sample["answer"],
            "expected_verdict": sample.get(
                "expected_verdict"
            ),
            "evaluation": evaluation
        }

        results.append(result_item)

        completed_ids.add(sample_id)

        # Remove an older failure for this sample.
        failed_samples = [
            item
            for item in failed_samples
            if item.get("sample_id") != sample_id
            and item.get("question") != sample.get("question")
        ]

        print(
            "Expected:",
            sample.get("expected_verdict")
        )

        print(
            "Predicted:",
            evaluation["verdict"]
        )

        print(
            "Total claims:",
            evaluation["total_claims"]
        )

        print(
            "Supported claims:",
            evaluation["supported_claims"]
        )

        print(
            "Unsupported claims:",
            evaluation["unsupported_claim_count"]
        )

        print(
            "Faithfulness score:",
            evaluation["faithfulness_score"]
        )

        # Save successful evaluation immediately.
        save_checkpoint()

        # Delay between API requests.
        time.sleep(REQUEST_DELAY)

    except Exception as error:

        print(
            "Evaluation failed:",
            error
        )

        # Update the failure record for this sample.
        failed_samples = [
            item
            for item in failed_samples
            if item.get("sample_id") != sample_id
            and item.get("question") != sample.get("question")
        ]

        failed_samples.append({
            "sample_id": sample_id,
            "question": sample.get("question"),
            "error": str(error)
        })

        # Save successful and failed results.
        save_checkpoint()

        # Stop further requests when the API quota
        # or rate limit has been reached.
        if is_rate_limit_error(error):

            print(
                "\nAPI RATE LIMIT DETECTED."
            )

            print(
                "Stopping evaluation to avoid unnecessary requests."
            )

            rate_limit_reached = True

            break


# --------------------------------------------------
# CALCULATE FINAL METRICS
# --------------------------------------------------

scores = [
    item["evaluation"]["faithfulness_score"]
    for item in results
    if item["evaluation"]["faithfulness_score"] is not None
]

average_score = None

if scores:

    average_score = round(
        sum(scores) / len(scores),
        2
    )

benchmark_metrics = calculate_benchmark_metrics(
    results
)


# --------------------------------------------------
# SAVE FINAL RESULTS
# --------------------------------------------------

save_checkpoint()


# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

print("\n================================")

print(
    "FAITHFULNESS EVALUATION REPORT"
)

print("================================")

print(
    "Total samples:",
    len(evaluations)
)

print(
    "Successfully evaluated:",
    len(results)
)

print(
    "Failed samples:",
    len(failed_samples)
)

print(
    "Not yet evaluated:",
    max(0, len(evaluations) - len(results) - len({
        item.get("sample_id")
        for item in failed_samples
        if item.get("sample_id")
    }))
)

if average_score is not None:

    print(
        "Average faithfulness:",
        f"{average_score}%"
    )

else:

    print(
        "Average faithfulness: Not available"
    )


print("\nBENCHMARK CLASSIFICATION")

print(
    "Correct predictions:",
    benchmark_metrics["correct_predictions"]
)

print(
    "Evaluated labelled samples:",
    benchmark_metrics["evaluated_labelled_samples"]
)

print(
    "Classification accuracy:",
    benchmark_metrics["classification_accuracy"]
)

print("\nCONFUSION MATRIX")

print(
    json.dumps(
        benchmark_metrics["confusion_matrix"],
        indent=4
    )
)

if rate_limit_reached:

    print(
        "\nEvaluation paused because of an API rate limit."
    )

    print(
        "Run the script again when API quota is available."
    )


print("\nResults saved to:")

print(RESULTS_PATH)
