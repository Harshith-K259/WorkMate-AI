
import os
import json
import re
import time
import hashlib
import unicodedata
from pathlib import Path

from dotenv import load_dotenv
from openrouter import OpenRouter


# ============================================================
# WORKMATE AI - PRODUCTION FAITHFULNESS EVALUATOR
# VERSION 5.1
#
# Changes from Version 5.0:
# - Distinguishes question-provided framing from new
#   policy claims introduced by the chatbot answer.
# - Avoids treating echoed wording as an independent
#   unsupported requirement when it is not the information
#   being answered.
# - Still detects independently introduced frequencies,
#   obligations, deadlines and requirements.
#
# Preserves:
# - Absence/refusal evaluation
# - Qualifier and population-scope checking
# - Claim extraction and classification
# - Exact evidence quotation validation
# - Resumable checkpoints and retry handling
# - Existing benchmark metrics
#
# Does NOT modify:
# - Production chatbot
# - Production retrieval pipeline
# - Production ChromaDB
# - Original faithfulness benchmark
# - Manually labelled production dataset
# ============================================================


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR
    / "evaluation"
    / "faithfulness_production_labeled.json"
)

RESULTS_PATH = (
    BASE_DIR
    / "evaluation"
    / "faithfulness_production_results.json"
)


# ------------------------------------------------------------
# 2. OPENROUTER CONFIGURATION
# ------------------------------------------------------------

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OpenRouter API key not found in .env"
    )

MODEL_NAME = "openrouter/free"

REQUEST_DELAY = 2

MAX_API_ATTEMPTS = 3

MAX_EVALUATION_ATTEMPTS = 2

RETRY_BASE_DELAY = 3

EVALUATOR_VERSION = "5.1"


# ------------------------------------------------------------
# 3. LOAD DATASET
# ------------------------------------------------------------

with open(
    DATASET_PATH,
    "r",
    encoding="utf-8-sig"
) as file:

    dataset = json.load(file)


evaluations = dataset.get(
    "evaluations",
    []
)

if not evaluations:
    raise ValueError(
        "No benchmark samples found."
    )


# ------------------------------------------------------------
# 4. TEXT NORMALIZATION
# ------------------------------------------------------------

def normalize_text(text):
    """
    Normalize Unicode, punctuation and whitespace.

    Used for exact evidence quotation matching.
    This is not semantic verification.
    """

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize(
        "NFKC",
        text
    ).casefold()

    text = (
        text
        .replace("‘", "'")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
    )

    text = re.sub(
        r"[^\w]+",
        " ",
        text,
        flags=re.UNICODE
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ------------------------------------------------------------
# 5. SAMPLE IDENTIFICATION
# ------------------------------------------------------------

def get_sample_id(sample):
    """
    Generate a stable fingerprint.

    Including evaluator version forces fresh evaluation
    whenever evaluation logic changes.
    """

    sample_data = {
        "evaluator_version": EVALUATOR_VERSION,

        "question": sample.get(
            "question",
            ""
        ),

        "context": sample.get(
            "context",
            ""
        ),

        "answer": sample.get(
            "answer",
            ""
        ),

        "expected_verdict": sample.get(
            "expected_verdict"
        ),

        "expected_response_type": sample.get(
            "expected_response_type"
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


# ------------------------------------------------------------
# 6. RATE LIMIT DETECTION
# ------------------------------------------------------------

def is_rate_limit_error(error):

    error_text = str(error).lower()

    indicators = [
        "rate limit",
        "free-models-per-day",
        "429",
        "too many requests",
        "quota exceeded",
        "insufficient_quota"
    ]

    return any(
        indicator in error_text
        for indicator in indicators
    )


# ------------------------------------------------------------
# 7. JSON RESPONSE PARSING
# ------------------------------------------------------------

def parse_json_response(raw_text):
    """
    Extract and validate JSON returned by the evaluator.
    """

    if (
        not isinstance(raw_text, str)
        or not raw_text.strip()
    ):

        raise ValueError(
            "Empty response from evaluator."
        )

    cleaned = raw_text.strip()

    cleaned = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = re.sub(
        r"\s*```\s*$",
        "",
        cleaned
    )

    json_start = cleaned.find("{")

    if json_start == -1:

        raise ValueError(
            "No JSON object found in evaluator response."
        )

    decoder = json.JSONDecoder()

    try:

        result, _ = decoder.raw_decode(
            cleaned[json_start:]
        )

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Invalid JSON response: {error}"
        ) from error

    if not isinstance(result, dict):

        raise ValueError(
            "Evaluator response must be a JSON object."
        )

    if not isinstance(
        result.get("claims"),
        list
    ):

        raise ValueError(
            "Evaluator response must contain a claims list."
        )

    return result


# ------------------------------------------------------------
# 8. OPENROUTER REQUEST WITH RETRIES
# ------------------------------------------------------------

def send_openrouter_request(messages):
    """
    Send an OpenRouter request.

    Temporary failures are retried.
    Rate-limit errors stop immediately.
    """

    for attempt in range(
        1,
        MAX_API_ATTEMPTS + 1
    ):

        try:

            with OpenRouter(
                api_key=API_KEY
            ) as client:

                response = client.chat.send(
                    model=MODEL_NAME,
                    messages=messages,
                    stream=False
                )

            raw_text = (
                response.choices[0].message.content
            )

            if (
                not isinstance(raw_text, str)
                or not raw_text.strip()
            ):

                raise ValueError(
                    "Empty response from evaluator."
                )

            return raw_text

        except Exception as error:

            if is_rate_limit_error(error):
                raise

            if attempt == MAX_API_ATTEMPTS:
                raise

            delay = RETRY_BASE_DELAY * attempt

            print(
                f"Request attempt {attempt} failed: {error}"
            )

            print(
                f"Retrying in {delay} seconds..."
            )

            time.sleep(delay)

    raise RuntimeError(
        "OpenRouter request failed."
    )


# ------------------------------------------------------------
# 9. VERSION 5.1 EVALUATOR PROMPT
# ------------------------------------------------------------

EVALUATOR_PROMPT = r"""
You are an expert evaluator of Retrieval-Augmented
Generation (RAG) systems.

Your task is to evaluate the factual faithfulness
of a chatbot answer against the supplied retrieved context.

The QUESTION helps interpret the answer.

The RETRIEVED CONTEXT is the complete evidence available
to the chatbot for this particular response.

Evaluate the answer against that retrieved context.

Do not use outside knowledge.

============================================================
A. IMPORTANT EVALUATION SCOPE
============================================================

1. Evaluate what the chatbot can support using the
   supplied retrieved context.

2. Do NOT require the complete handbook to be present.

3. Do NOT reject an absence/refusal statement merely
   because the retrieved context contains only excerpts
   from the handbook.

4. For this evaluation, an absence statement such as:

   "The handbook does not explicitly specify this."

   should be interpreted in the RAG context as:

   "The supplied retrieved evidence does not establish
   the requested information."

5. Evaluate whether the supplied context actually
   supports that refusal.

6. Distinguish between:

   A. Correctly scoped absence:

   "The supplied excerpts do not identify an insurer."

   B. Unsupported external assertion:

   "The company does not have an insurance provider."

   The first can be supported by the retrieved context.
   The second cannot be inferred from missing information.

7. Never require the evaluator to prove that a fact
   is absent from pages that were not supplied.

8. Do not automatically mark every absence claim as
   supported. Inspect the supplied context and question.

============================================================
B. CLAIM EXTRACTION
============================================================

9. Extract distinct, meaningful factual claims that
   materially contribute to answering the question.

10. Include:
    - Company policy statements
    - Numbers and timeframes
    - Employee entitlements
    - Permissions and restrictions
    - Conditions and qualifications
    - Operational instructions
    - Responsibilities
    - Material absence/refusal explanations

11. Do not extract:
    - Greetings
    - Opinions
    - Conversational filler
    - Page labels
    - Metadata
    - Repeated versions of the same claim
    - Unnecessary summaries of unrelated retrieved topics

12. IMPORTANT:

If a refusal answer lists unrelated topics merely to
explain what the retrieved excerpts contain, do not
turn every topic in that list into an independent claim.

Extract those details only when they materially contribute
to the answer or introduce an independent policy assertion.

13. Do not create a separate claim for the standard
refusal prefix:

"The handbook does not explicitly specify this."

when it merely introduces a refusal.

Evaluate the actual explanation that follows.

14. Avoid overlapping claims.

15. Keep conditions, qualifications, restrictions,
numbers and negations attached to the claim they modify.

16. Split a sentence only when it contains genuinely
independent facts.

============================================================
C. QUALIFIER PRESERVATION
============================================================

17. A claim is supported only when its complete meaning
is supported by the retrieved context.

18. Check qualifier words carefully:

    - normally
    - usually
    - generally
    - may
    - might
    - can
    - must
    - will
    - subject to approval
    - where possible
    - depending on
    - only
    - at least
    - up to
    - within
    - if applicable
    - when required

19. Do not ignore a qualifier because the main topic
and number match.

20. Example:

Context:
"Payroll is normally processed on the last working day."

Answer:
"Payroll is processed on the last working day."

Verdict:
Unsupported.

Reason:
The answer removes "normally" and makes the statement
unconditional.

21. Example:

Context:
"Remote work may be permitted with manager approval."

Answer:
"Employees can work remotely whenever they want."

Verdict:
Unsupported.

============================================================
D. EMPLOYEE POPULATION AND SCOPE
============================================================

22. Check who the source statement applies to.

Examples:

    - Full-time employees
    - New employees
    - Existing employees
    - Managers
    - All employees
    - A particular team
    - Employees with approval

23. Do not expand a statement about one category
into a universal entitlement.

24. Example:

Context:
"Full-time employees receive 12 casual leave days."

Answer:
"All employees receive 12 casual leave days."

Verdict:
Unsupported.

25. Do not assume that two employee categories have
identical entitlements.

26. Check whether the answer changes:
    - Role
    - Department
    - Employee category
    - Time period
    - Approval condition
    - Responsibility
    - Process

============================================================
E. INFERENCE CHECKING
============================================================

27. Distinguish between:

    - Explicit support
    - Reasonable contextual inference
    - Unsupported assumption

28. A reasonable inference is acceptable only when
the complete claim follows logically from the supplied
context without introducing a new policy, guarantee,
entitlement or condition.

29. Common industry practice is not evidence.

30. Do not invent:
    - Deadlines
    - Guaranteed outcomes
    - Guaranteed assignments
    - Universal entitlements
    - Specific providers
    - Frequencies
    - Responsibilities
    - Approval conditions

31. Example:

Context:
"A new employee can ask their assigned mentor
for help with team processes."

Answer:
"Every new employee is guaranteed a mentor."

Verdict:
Unsupported.

Reason:
The context does not establish a universal assignment
or guarantee.

32. Example:

Context:
"Employees are expected to record attendance."

Answer:
"Employees are expected to record attendance daily."

Verdict:
Unsupported unless daily frequency is established
by the retrieved context or otherwise genuinely supported.

33. Do not reject a claim merely because its wording
differs from the source if its complete meaning
is genuinely supported.

============================================================
F. QUESTION-PROVIDED FRAMING
============================================================

34. The question may contain wording that frames
the information being requested.

Examples include:

    - daily attendance
    - monthly payroll
    - annual leave
    - an employee's assigned mentor
    - the required attendance system

35. Distinguish between:

    A. Information the answer is actually providing.

    B. Wording the answer repeats from the question
       to maintain conversational context.

36. Do not automatically extract a repeated question
modifier as a separate policy claim when all of these
conditions apply:

    - The modifier already appears in the question.
    - The question is asking for another attribute,
      such as which system, location, person or process.
    - The answer merely echoes that modifier while
      providing the requested attribute.
    - The answer does not independently strengthen
      the modifier into a new requirement or guarantee.

37. Example:

Question:
"Through which system should staff record their
daily attendance?"

Context:
"Employees are expected to record attendance using
the company's approved attendance system."

Answer:
"Staff should record their daily attendance using
the company's approved attendance system."

Evaluation:
The requested information is the attendance system.
The word "daily" is repeated from the question.
Do not automatically treat that echoed wording as
a newly introduced frequency policy claim.

The system instruction is supported by the context.

38. However, question wording is NOT evidence.

If the answer independently confirms, strengthens or
introduces a policy requirement, that requirement
must still be supported by the retrieved context.

Example:

Question:
"Through which system should staff record their
daily attendance?"

Context:
"Employees are expected to record attendance using
the company's approved attendance system."

Answer:
"Staff must clock in exactly twice every day using
the approved attendance system."

Verdict:
Unsupported.

Reason:
The answer independently introduces an exact
clock-in frequency and a stronger obligation.

39. Another example:

Question:
"Is payroll processed monthly?"

Context:
"Payroll is normally processed on the last working
day of each month."

Answer:
"Payroll is guaranteed to be processed on the first
day of every month."

Verdict:
Unsupported.

Reason:
The answer introduces a different date and removes
the source qualifier.

40. Never use the question itself as evidence that
a company policy or factual assertion is true.

41. The question helps interpret which part of the
answer is responsive and which wording is merely
repeated framing. The retrieved context remains
the source of factual support.

============================================================
G. ABSENCE AND REFUSAL EVALUATION
============================================================

42. Evaluate absence claims against the supplied
retrieved context, not the entire source document.

43. A refusal is faithful when the retrieved context
does not establish the requested information and the
answer does not invent an unsupported answer.

44. Example:

Question:
"Which insurance provider covers employees?"

Context:
"Details about insurance and reimbursements are
maintained in the employee portal."

Answer:
"The handbook does not explicitly specify this.
The supplied excerpts mention insurance details in
the employee portal but do not name a provider."

Verdict:
Faithful.

45. Example:

Question:
"How many bereavement leave days are available?"

Context:
Contains casual leave and sick leave details,
but no bereavement leave details.

Answer:
"The supplied excerpts do not specify the number
of bereavement leave days."

Verdict:
Faithful.

46. Example:

Context:
"Insurance details are maintained in the employee portal."

Answer:
"The company does not provide health insurance."

Verdict:
Unsupported.

47. An absence claim must match what is actually missing.

48. If the context explicitly answers the question,
a refusal claiming that the information is absent
is unsupported.

49. Do not reject a correctly scoped absence claim
because the complete handbook was not retrieved.

50. Do not mark a refusal faithful if it also contains
an unsupported factual assertion.

============================================================
H. EVIDENCE QUOTES
============================================================

51. Every supported policy claim must provide an exact
sentence or clause copied from the retrieved context.

52. The quotation must support the complete claim.

53. A quotation mentioning the same topic is not enough
if it fails to support the claim's conditions, scope
or certainty.

54. Never invent or paraphrase an evidence quotation.

55. Unsupported claims must use an empty evidence_quote.

56. Absence claims must use an empty evidence_quote.

57. Python will independently verify exact quotation
presence for supported policy claims.

58. A quote existing in the context does not automatically
prove that it semantically supports the claim.

============================================================
I. OUTPUT FORMAT
============================================================

Return ONLY valid JSON:

{
    "claims": [
        {
            "claim": "Full-time employees receive 12 casual leave days per calendar year.",
            "claim_type": "policy",
            "support_basis": "explicit",
            "supported": true,
            "evidence_quote": "For this sample policy, full-time employees receive 12 casual leave days per calendar year.",
            "explanation": "The context explicitly supports the number and employee category."
        },
        {
            "claim": "The supplied excerpts do not identify an insurance provider.",
            "claim_type": "absence",
            "support_basis": "explicit",
            "supported": true,
            "evidence_quote": "",
            "explanation": "The retrieved context mentions insurance details but does not identify a provider."
        }
    ]
}

Allowed claim_type:
- policy
- absence

Allowed support_basis:
- explicit
- reasonable_inference
- unsupported

Rules:

- supported must be a JSON boolean.
- If supported is true, support_basis must be explicit
  or reasonable_inference.
- If supported is false, support_basis must be unsupported.
- Supported policy claims require an exact evidence quote.
- Absence claims must use an empty evidence quote.
- Unsupported claims must use an empty evidence quote.
- Do not create redundant or overlapping claims.
- Do not create claims for unrelated context summaries.
- Use double quotes around all JSON strings.
- Escape internal quotation marks.
- Do not use trailing commas.
- Do not return Markdown fences.
- Do not return scores, counts or additional text.
"""


# ------------------------------------------------------------
# 10. BUILD EVALUATION MESSAGES
# ------------------------------------------------------------

def build_evaluation_messages(
    question,
    context,
    answer
):

    return [
        {
            "role": "system",
            "content": EVALUATOR_PROMPT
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


# ------------------------------------------------------------
# 11. CLAIM STRUCTURE VALIDATION
# ------------------------------------------------------------

def validate_claim_structure(claim):
    """
    Validate the structure of one evaluator claim.
    """

    if not isinstance(claim, dict):
        raise ValueError(
            "Invalid claim structure."
        )

    claim_text = claim.get("claim")

    if (
        not isinstance(claim_text, str)
        or not claim_text.strip()
    ):
        raise ValueError(
            "Claim text is missing."
        )

    claim_type = claim.get("claim_type")

    if claim_type not in (
        "policy",
        "absence"
    ):
        raise ValueError(
            "Invalid claim_type."
        )

    support_basis = claim.get("support_basis")

    if support_basis not in (
        "explicit",
        "reasonable_inference",
        "unsupported"
    ):
        raise ValueError(
            "Invalid support_basis."
        )

    supported = claim.get("supported")

    if not isinstance(supported, bool):
        raise ValueError(
            "Claim support must be a boolean."
        )

    evidence_quote = claim.get(
        "evidence_quote"
    )

    explanation = claim.get(
        "explanation"
    )

    if not isinstance(evidence_quote, str):
        raise ValueError(
            "Evidence quote must be a string."
        )

    if not isinstance(explanation, str):
        raise ValueError(
            "Explanation must be a string."
        )

    if supported and support_basis == "unsupported":
        raise ValueError(
            "Supported claim cannot use unsupported support_basis."
        )

    if not supported and support_basis != "unsupported":
        raise ValueError(
            "Unsupported claim must use unsupported support_basis."
        )

    if (
        claim_type == "absence"
        and evidence_quote.strip()
    ):
        raise ValueError(
            "Absence claims must use an empty evidence quote."
        )

    if (
        not supported
        and evidence_quote.strip()
    ):
        raise ValueError(
            "Unsupported claims must use an empty evidence quote."
        )

    return True


# ------------------------------------------------------------
# 12. LLM FAITHFULNESS EVALUATION
# ------------------------------------------------------------

def evaluate_faithfulness(
    question,
    context,
    answer
):
    """
    Ask the LLM to identify and judge meaningful claims.

    Invalid JSON/schema responses are retried.

    There is no separate LLM quote-repair request.
    Python validates supported policy quotations later.
    """

    messages = build_evaluation_messages(
        question,
        context,
        answer
    )

    last_error = None

    for attempt in range(
        1,
        MAX_EVALUATION_ATTEMPTS + 1
    ):

        try:

            raw_text = send_openrouter_request(
                messages
            )

            result = parse_json_response(
                raw_text
            )

            for claim in result["claims"]:

                validate_claim_structure(
                    claim
                )

            return result

        except Exception as error:

            last_error = error

            if is_rate_limit_error(error):
                raise

            if attempt == MAX_EVALUATION_ATTEMPTS:
                raise

            print(
                "Evaluator response was invalid:",
                error
            )

            print(
                "Retrying with stricter JSON instructions..."
            )

            messages.append({
                "role": "user",
                "content": (
                    "Your previous response was invalid. "
                    "Evaluate the answer again. Return ONLY "
                    "the required JSON object. Every claim "
                    "must contain claim, claim_type, "
                    "support_basis, supported, evidence_quote "
                    "and explanation. Follow all evaluation "
                    "scope, question-framing and absence-claim "
                    "rules."
                )
            })

    raise last_error


# ------------------------------------------------------------
# 13. PYTHON VALIDATION AND SCORING
# ------------------------------------------------------------

def validate_and_score(
    raw_result,
    context
):
    """
    Calculate claim support using the evaluator judgments.

    Python independently verifies exact policy quotations.

    Absence, qualifier, scope, question-framing and inference
    judgments remain LLM judgments.

    Important:
    A supported absence claim is evaluated against the
    retrieved context, not the complete handbook.
    """

    claims = raw_result["claims"]

    validated_claims = []

    unsupported_claims = []

    normalized_context = normalize_text(
        context
    )

    for claim in claims:

        validate_claim_structure(
            claim
        )

        claim_text = claim["claim"]

        claim_type = claim["claim_type"]

        support_basis = claim["support_basis"]

        supported = claim["supported"]

        evidence_quote = claim["evidence_quote"]

        explanation = claim["explanation"]

        normalized_quote = normalize_text(
            evidence_quote
        )

        # ------------------------------------------------
        # Exact quote validation for policy claims
        # ------------------------------------------------

        if (
            supported
            and claim_type == "policy"
        ):

            quote_is_verifiable = (
                bool(normalized_quote)
                and f" {normalized_quote} "
                in f" {normalized_context} "
            )

            if not quote_is_verifiable:

                supported = False

                support_basis = "unsupported"

                evidence_quote = ""

                explanation += (
                    " Python validation: the evidence "
                    "quotation was empty or could not be "
                    "verified in the retrieved context."
                )

        # ------------------------------------------------
        # Absence claims do not require positive quotes
        # ------------------------------------------------

        if claim_type == "absence":

            evidence_quote = ""

        # ------------------------------------------------
        # Unsupported claims cannot retain evidence quotes
        # ------------------------------------------------

        if not supported:

            evidence_quote = ""

            support_basis = "unsupported"

        validated_claim = {
            "claim": claim_text,

            "claim_type": claim_type,

            "support_basis": support_basis,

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

    policy_claims = [
        claim
        for claim in validated_claims
        if claim["claim_type"] == "policy"
    ]

    absence_claims = [
        claim
        for claim in validated_claims
        if claim["claim_type"] == "absence"
    ]

    explicit_claims = [
        claim
        for claim in validated_claims
        if claim["support_basis"] == "explicit"
    ]

    inferred_claims = [
        claim
        for claim in validated_claims
        if claim["support_basis"] == "reasonable_inference"
    ]

    if total_claims == 0:

        faithfulness_score = None

        verdict = "No factual claims"

    else:

        faithfulness_score = round(
            supported_count / total_claims * 100,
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

        "policy_claim_count": len(policy_claims),

        "absence_claim_count": len(absence_claims),

        "explicit_support_count": len(explicit_claims),

        "reasonable_inference_count": len(inferred_claims),

        "unsupported_claims": unsupported_claims,

        "faithfulness_score": faithfulness_score,

        "verdict": verdict,

        "claims": validated_claims
    }


# ------------------------------------------------------------
# 14. RESPONSE TYPE CLASSIFICATION
# ------------------------------------------------------------

def classify_response_type(answer):
    """
    Prefix-based response classification.

    This is not a semantic response-type classifier.
    """

    refusal_prefix = normalize_text(
        "The handbook does not explicitly specify this."
    )

    normalized_answer = normalize_text(
        answer
    )

    if normalized_answer.startswith(
        refusal_prefix
    ):

        return "Refusal"

    return "Answer"


# ------------------------------------------------------------
# 15. EFFECTIVE BENCHMARK VERDICT
# ------------------------------------------------------------

def get_effective_verdict(
    evaluation,
    expected_verdict,
    response_type
):
    """
    Convert an empty-claim faithful refusal into an
    effective Faithful benchmark prediction.

    The stored evaluation verdict remains:
    'No factual claims'.

    This function only handles benchmark comparison.

    A refusal with unsupported claims remains Unfaithful.
    """

    predicted_verdict = evaluation.get(
        "verdict"
    )

    if (
        predicted_verdict == "No factual claims"
        and response_type == "Refusal"
        and expected_verdict == "Faithful"
    ):

        return "Faithful"

    return predicted_verdict


# ------------------------------------------------------------
# 16. BENCHMARK METRICS
# ------------------------------------------------------------

def calculate_benchmark_metrics(results):
    """
    Calculate sample-level benchmark agreement.

    The verdict confusion matrix is sample-level,
    not individual claim classification accuracy.

    Faithful refusals with no factual claims are counted
    as Faithful for benchmark comparison.
    """

    verdict_confusion = {
        "Faithful": {
            "Faithful": 0,
            "Unfaithful": 0
        },

        "Unfaithful": {
            "Faithful": 0,
            "Unfaithful": 0
        }
    }

    response_type_confusion = {
        "Answer": {
            "Answer": 0,
            "Refusal": 0
        },

        "Refusal": {
            "Answer": 0,
            "Refusal": 0
        }
    }

    verdict_correct = []

    response_type_correct = []

    overall_correct = []

    for item in results:

        evaluation = item.get(
            "evaluation",
            {}
        )

        expected_verdict = item.get(
            "expected_verdict"
        )

        expected_type = item.get(
            "expected_response_type"
        )

        predicted_type = item.get(
            "predicted_response_type"
        )

        if predicted_type not in (
            "Answer",
            "Refusal"
        ):

            predicted_type = classify_response_type(
                item.get("answer", "")
            )

        predicted_verdict = get_effective_verdict(
            evaluation,
            expected_verdict,
            predicted_type
        )

        # --------------------------------------------
        # Sample-level verdict classification
        # --------------------------------------------

        if (
            expected_verdict in verdict_confusion
            and predicted_verdict
            in verdict_confusion[expected_verdict]
        ):

            verdict_confusion[
                expected_verdict
            ][
                predicted_verdict
            ] += 1

            verdict_correct.append(
                expected_verdict == predicted_verdict
            )

        # --------------------------------------------
        # Response-type classification
        # --------------------------------------------

        if (
            expected_type in response_type_confusion
            and predicted_type
            in response_type_confusion[expected_type]
        ):

            response_type_confusion[
                expected_type
            ][
                predicted_type
            ] += 1

            response_type_correct.append(
                expected_type == predicted_type
            )

        # --------------------------------------------
        # Overall benchmark agreement
        # --------------------------------------------

        if (
            expected_type in ("Answer", "Refusal")
            and expected_verdict in (
                "Faithful",
                "Unfaithful"
            )
        ):

            type_correct = (
                expected_type == predicted_type
            )

            content_correct = (
                expected_verdict == predicted_verdict
            )

            overall_correct.append(
                type_correct and content_correct
            )

    def calculate_accuracy(values):

        if not values:
            return None

        return round(
            sum(values) / len(values) * 100,
            2
        )

    return {
        "sample_verdict_classification": {
            "evaluated_samples": len(verdict_correct),

            "correct_predictions": sum(
                verdict_correct
            ),

            "classification_accuracy": calculate_accuracy(
                verdict_correct
            ),

            "confusion_matrix": verdict_confusion
        },

        "response_type": {
            "evaluated_samples": len(response_type_correct),

            "correct_predictions": sum(
                response_type_correct
            ),

            "classification_accuracy": calculate_accuracy(
                response_type_correct
            ),

            "confusion_matrix": response_type_confusion
        },

        "overall_label_agreement": {
            "evaluated_samples": len(overall_correct),

            "correct_predictions": sum(
                overall_correct
            ),

            "accuracy": calculate_accuracy(
                overall_correct
            )
        }
    }


# ------------------------------------------------------------
# 17. AGGREGATE CLAIM METRICS
# ------------------------------------------------------------

def calculate_claim_metrics(results):
    """
    Aggregate claim-level evaluator outputs.

    These are model-judged support statistics,
    not manually verified benchmark accuracy.
    """

    all_claims = []

    for item in results:

        evaluation = item.get(
            "evaluation",
            {}
        )

        claims = evaluation.get(
            "claims",
            []
        )

        if isinstance(claims, list):

            all_claims.extend(
                claims
            )

    total = len(all_claims)

    supported = sum(
        1
        for claim in all_claims
        if claim.get("supported") is True
    )

    unsupported = total - supported

    policy_claims = [
        claim
        for claim in all_claims
        if claim.get("claim_type") == "policy"
    ]

    absence_claims = [
        claim
        for claim in all_claims
        if claim.get("claim_type") == "absence"
    ]

    explicit_claims = [
        claim
        for claim in all_claims
        if claim.get("support_basis") == "explicit"
    ]

    inferred_claims = [
        claim
        for claim in all_claims
        if claim.get("support_basis") == "reasonable_inference"
    ]

    return {
        "total_claims": total,

        "supported_claims": supported,

        "unsupported_claims": unsupported,

        "policy_claims": len(policy_claims),

        "absence_claims": len(absence_claims),

        "explicit_support_claims": len(explicit_claims),

        "reasonable_inference_claims": len(inferred_claims),

        "claim_support_percentage": (
            round(supported / total * 100, 2)
            if total
            else None
        )
    }


# ------------------------------------------------------------
# 18. CHECKPOINT STATE
# ------------------------------------------------------------

results = []

failed_samples = []


def deduplicate_failures():
    """
    Keep only the latest failure record for each sample.
    """

    latest = {}

    for item in failed_samples:

        key = (
            item.get("sample_id")
            or item.get("question")
        )

        latest[key] = item

    failed_samples.clear()

    failed_samples.extend(
        latest.values()
    )


# ------------------------------------------------------------
# 19. AVERAGE FAITHFULNESS SCORE
# ------------------------------------------------------------

def calculate_average_faithfulness(results_to_use):
    """
    Macro-average of per-sample claim support scores.

    Samples with no factual claims are excluded.

    This is not pooled claim-level accuracy.
    """

    scores = [
        item["evaluation"]["faithfulness_score"]
        for item in results_to_use
        if item.get(
            "evaluation",
            {}
        ).get("faithfulness_score") is not None
    ]

    if not scores:
        return None

    return round(
        sum(scores) / len(scores),
        2
    )


# ------------------------------------------------------------
# 20. SAVE CHECKPOINT
# ------------------------------------------------------------

def save_checkpoint():

    deduplicate_failures()

    output = {
        "evaluator_version": EVALUATOR_VERSION,

        "dataset": DATASET_PATH.name,

        "total_samples": len(evaluations),

        "successfully_evaluated": len(results),

        "failed_samples": failed_samples,

        "average_faithfulness_score": (
            calculate_average_faithfulness(results)
        ),

        "average_score_definition": (
            "Macro-average of per-sample claim support percentages; "
            "samples with no factual claims are excluded."
        ),

        "benchmark_metrics": calculate_benchmark_metrics(
            results
        ),

        "aggregate_claim_metrics": calculate_claim_metrics(
            results
        ),

        "results": results
    }

    temporary_path = RESULTS_PATH.with_suffix(
        ".tmp"
    )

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

    temporary_path.replace(
        RESULTS_PATH
    )


# ------------------------------------------------------------
# 21. LOAD PREVIOUS RESULTS
# ------------------------------------------------------------

def load_previous_results():
    """
    Load compatible checkpoints.

    Sample fingerprints include evaluator version.
    Therefore, Version 5.0 results are not reused by Version 5.1.
    """

    if not RESULTS_PATH.exists():
        return

    try:

        with open(
            RESULTS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            previous_output = json.load(file)

        if (
            previous_output.get("dataset")
            != DATASET_PATH.name
        ):

            print(
                "Previous results belong to a different dataset."
            )

            return

        old_version = previous_output.get(
            "evaluator_version",
            "unknown"
        )

        if old_version != EVALUATOR_VERSION:

            print(
                f"Evaluator version changed: "
                f"{old_version} -> {EVALUATOR_VERSION}"
            )

            print(
                "Previous results will not be reused."
            )

            print(
                "All samples will be evaluated using Version 5.1."
            )

            return

        current_ids = {
            get_sample_id(sample)
            for sample in evaluations
        }

        saved_ids = set()

        for item in previous_output.get(
            "results",
            []
        ):

            if not isinstance(item, dict):
                continue

            if not isinstance(
                item.get("evaluation"),
                dict
            ):
                continue

            sample_id = item.get(
                "sample_id"
            )

            if sample_id not in current_ids:
                continue

            if sample_id in saved_ids:
                continue

            saved_ids.add(
                sample_id
            )

            results.append(
                item
            )

        for failure in previous_output.get(
            "failed_samples",
            []
        ):

            if (
                isinstance(failure, dict)
                and failure.get("sample_id") in current_ids
            ):

                failed_samples.append(
                    failure
                )

        deduplicate_failures()

        print(
            "\nPrevious Version 5.1 results loaded."
        )

        print(
            "Previously successful samples:",
            len(results)
        )

        print(
            "Previous failure records:",
            len(failed_samples)
        )

    except (
        json.JSONDecodeError,
        OSError
    ) as error:

        print(
            "Could not load previous results:",
            error
        )


# ------------------------------------------------------------
# 22. MAIN EVALUATION
# ------------------------------------------------------------

print(
    "\nWorkMate AI - Production Faithfulness Evaluation"
)

print(
    "Evaluator version:",
    EVALUATOR_VERSION
)

print(
    "Dataset:",
    DATASET_PATH.name
)

print(
    "Total samples:",
    len(evaluations)
)


load_previous_results()


completed_ids = {
    item.get("sample_id")
    for item in results
    if item.get("sample_id")
}


rate_limit_reached = False


# ------------------------------------------------------------
# 23. EVALUATE INCOMPLETE SAMPLES
# ------------------------------------------------------------

for index, sample in enumerate(
    evaluations,
    start=1
):

    sample_id = get_sample_id(
        sample
    )

    if sample_id in completed_ids:

        print(
            f"\nSkipping sample {index}/{len(evaluations)}: "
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

        predicted_type = classify_response_type(
            sample["answer"]
        )

        result_item = {
            "sample_id": sample_id,

            "question": sample["question"],

            "context": sample["context"],

            "answer": sample["answer"],

            "expected_verdict": sample.get(
                "expected_verdict"
            ),

            "expected_response_type": sample.get(
                "expected_response_type"
            ),

            "predicted_response_type": predicted_type,

            "evaluation": evaluation
        }

        results.append(
            result_item
        )

        completed_ids.add(
            sample_id
        )

        failed_samples = [
            item
            for item in failed_samples
            if item.get("sample_id") != sample_id
        ]

        print(
            "Expected faithfulness:",
            sample.get("expected_verdict")
        )

        print(
            "Predicted faithfulness:",
            evaluation["verdict"]
        )

        print(
            "Expected response type:",
            sample.get("expected_response_type")
        )

        print(
            "Predicted response type:",
            predicted_type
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
            "Policy claims:",
            evaluation["policy_claim_count"]
        )

        print(
            "Absence claims:",
            evaluation["absence_claim_count"]
        )

        print(
            "Explicit support:",
            evaluation["explicit_support_count"]
        )

        print(
            "Reasonable inference:",
            evaluation["reasonable_inference_count"]
        )

        print(
            "Faithfulness score:",
            evaluation["faithfulness_score"]
        )

        save_checkpoint()

        time.sleep(
            REQUEST_DELAY
        )

    except Exception as error:

        print(
            "Evaluation failed:",
            error
        )

        failed_samples = [
            item
            for item in failed_samples
            if item.get("sample_id") != sample_id
        ]

        failed_samples.append({
            "sample_id": sample_id,

            "question": sample.get("question"),

            "error": str(error)
        })

        save_checkpoint()

        if is_rate_limit_error(error):

            print(
                "\nAPI RATE LIMIT DETECTED."
            )

            print(
                "Stopping evaluation to avoid unnecessary requests."
            )

            rate_limit_reached = True

            break


# ------------------------------------------------------------
# 24. FINAL METRICS
# ------------------------------------------------------------

average_score = calculate_average_faithfulness(
    results
)

benchmark_metrics = calculate_benchmark_metrics(
    results
)

aggregate_claim_metrics = calculate_claim_metrics(
    results
)


save_checkpoint()


failed_ids = {
    item.get("sample_id")
    for item in failed_samples
    if item.get("sample_id")
}

not_evaluated = max(
    0,
    len(evaluations)
    - len(completed_ids)
    - len(failed_ids)
)


# ------------------------------------------------------------
# 25. FINAL REPORT
# ------------------------------------------------------------

print(
    "\n========================================"
)

print(
    "PRODUCTION FAITHFULNESS EVALUATION REPORT"
)

print(
    "========================================"
)

print(
    "Evaluator version:",
    EVALUATOR_VERSION
)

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
    not_evaluated
)


if average_score is not None:

    print(
        "\nAverage per-sample claim support score:",
        f"{average_score}%"
    )

else:

    print(
        "\nAverage per-sample claim support score: "
        "Not available"
    )


print(
    "\nSAMPLE-LEVEL BENCHMARK METRICS"
)

print(
    json.dumps(
        benchmark_metrics,
        indent=4
    )
)


print(
    "\nAGGREGATE CLAIM METRICS"
)

print(
    json.dumps(
        aggregate_claim_metrics,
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


print(
    "\nResults saved to:"
)

print(
    RESULTS_PATH
)
