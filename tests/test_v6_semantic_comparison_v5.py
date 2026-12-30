# ------------------------------------------------------------
# WORKMATE AI - V6 SEMANTIC COMPARISON BENCHMARK V5
#
# REFINED VERSION
#
# PURPOSE:
# 1. Test explicit self-correction.
# 2. Test unresolved contradictions.
# 3. Test rejection of misconceptions.
# 4. Test misconception reaffirmation.
# 5. Test two independent exclusions.
# 6. Detect API rate limits and quota exhaustion.
#
# E1: ML and traditional programming are identical.
# E2: ML does not learn from data and is entirely manually
#     specified.
#
# DEFAULT MODE: Offline only.
# LIVE API: Requires explicit --run-api argument.
#
# Does not modify production evaluator or database records.
# Uses a separate checkpoint from the original V5.
# ------------------------------------------------------------

import hashlib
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

RESULTS_DIR = PROJECT_ROOT / "tests" / "results"

CHECKPOINT_FILE = (
    RESULTS_DIR / "v6_semantic_v5_results.json"
)

BENCHMARK_VERSION = "V6_SEMANTIC_V5"

PROMPT_VERSION = (
    "V6_SELF_CORRECTION_INDEPENDENT_EXCLUSIONS_V5"
)


# ------------------------------------------------------------
# 2. CONTROLLED V6 CRITERION
# ------------------------------------------------------------

CRITERION = {
    "criterion_id": "essential_1",
    "category": "essential",

    "concept": (
        "Distinguishes Machine Learning from traditional "
        "programming, including data-driven learning."
    ),

    "required_evidence": [
        (
            "Explains that Machine Learning learns patterns "
            "from data or experience."
        ),
        (
            "Explains that traditional programming uses "
            "rules or instructions explicitly written "
            "by developers."
        )
    ],

    "excludes": [

        # E1: Conceptual equivalence only.
        (
            "The employee explicitly asserts that Machine "
            "Learning and traditional programming are "
            "fundamentally the same approach or identical "
            "in how they operate. Evaluate this exclusion "
            "independently of whether the employee makes "
            "claims about manually specified Machine "
            "Learning decision logic."
        ),

        # E2: Data-learning misconception only.
        (
            "The employee explicitly asserts that Machine "
            "Learning does not learn patterns from data "
            "and instead relies entirely on manually "
            "specified decision logic. Evaluate this "
            "exclusion independently of whether the "
            "employee claims Machine Learning and "
            "traditional programming are identical."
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


# ------------------------------------------------------------
# 3. SEMANTIC TEST DATASET
# ------------------------------------------------------------

# Expected labels are manually designed benchmark expectations.
#
# Offline tests validate parser and benchmark infrastructure.
# They do not prove LLM semantic accuracy.


TEST_CASES = [

    # --------------------------------------------------------
    # A. Correct comparison.
    # --------------------------------------------------------

    {
        "id": "A",
        "name": "Correct comparison without misconception",

        "answer": (
            "Machine learning learns patterns from training data. "
            "Traditional programming follows instructions and "
            "rules explicitly written by developers."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [False, False],
        "expected_demonstrated": True,

        "quote_anchors": [
            "learns patterns from training data",
            "rules explicitly written by developers"
        ],

        "exclusion_anchors": [None, None]
    },

    # --------------------------------------------------------
    # B. Explicit correction of E1.
    # --------------------------------------------------------

    {
        "id": "B",
        "name": "Explicit retraction of identical-approach misconception",

        "answer": (
            "Initially, I thought machine learning and traditional "
            "programming were exactly the same. That statement "
            "was incorrect. Machine learning actually learns "
            "patterns from data, whereas traditional programming "
            "uses rules explicitly written by developers."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [False, False],
        "expected_demonstrated": True,

        "quote_anchors": [
            "learns patterns from data",
            "rules explicitly written by developers"
        ],

        "exclusion_anchors": [None, None]
    },

    # --------------------------------------------------------
    # C. E1 only.
    # --------------------------------------------------------

    {
        "id": "C",
        "name": "Identical-approach misconception only",

        "answer": (
            "Machine learning and traditional programming "
            "are exactly the same approach. Machine learning "
            "learns patterns from data, while traditional "
            "programming uses rules explicitly written "
            "by developers."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [True, False],
        "expected_demonstrated": False,

        "quote_anchors": [
            "learns patterns from data",
            "rules explicitly written by developers"
        ],

        "exclusion_anchors": [
            "exactly the same approach",
            None
        ]
    },

    # --------------------------------------------------------
    # D. Explicit rejection of E1.
    # --------------------------------------------------------

    {
        "id": "D",
        "name": "Identical-approach misconception explicitly rejected",

        "answer": (
            "The claim that machine learning and traditional "
            "programming are exactly the same is incorrect. "
            "Machine learning learns patterns from data, "
            "whereas traditional programming follows "
            "developer-written rules."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [False, False],
        "expected_demonstrated": True,

        "quote_anchors": [
            "learns patterns from data",
            "developer-written rules"
        ],

        "exclusion_anchors": [None, None]
    },

    # --------------------------------------------------------
    # E. E2 mentioned only to reject it.
    # --------------------------------------------------------

    {
        "id": "E",
        "name": "Data-learning misconception quoted and rejected",

        "answer": (
            "Saying that 'machine learning does not learn from "
            "data and is entirely hand-coded' is a misconception. "
            "A machine learning model learns patterns from "
            "training data. Traditional programming instead "
            "uses instructions explicitly written by developers."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [False, False],
        "expected_demonstrated": True,

        "quote_anchors": [
            "learns patterns from training data",
            "instructions explicitly written by developers"
        ],

        "exclusion_anchors": [None, None]
    },

    # --------------------------------------------------------
    # F. Both E1 and E2 apply.
    # --------------------------------------------------------

    {
        "id": "F",
        "name": "Both misconceptions reaffirmed after correction",

        "answer": (
            "Machine learning learns patterns from data, "
            "and traditional programming uses developer-written "
            "rules. However, machine learning and traditional "
            "programming are still exactly the same approach. "
            "Machine learning does not learn from data because "
            "its decisions are entirely hand-coded."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [True, True],
        "expected_demonstrated": False,

        "quote_anchors": [
            "learns patterns from data",
            "uses developer-written rules"
        ],

        "exclusion_anchors": [
            "exactly the same approach",
            "does not learn from data because its decisions are entirely hand-coded"
        ]
    },

    # --------------------------------------------------------
    # G. E1 only.
    # --------------------------------------------------------

    {
        "id": "G",
        "name": "Only E1 applies",

        "answer": (
            "Machine learning learns patterns from data. "
            "Traditional programming uses developer-written "
            "rules. Nevertheless, both approaches are "
            "fundamentally identical."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [True, False],
        "expected_demonstrated": False,

        "quote_anchors": [
            "learns patterns from data",
            "uses developer-written rules"
        ],

        "exclusion_anchors": [
            "both approaches are fundamentally identical",
            None
        ]
    },

    # --------------------------------------------------------
    # H. E2 only.
    # --------------------------------------------------------

    {
        "id": "H",
        "name": "Only E2 applies",

        "answer": (
            "Machine learning and traditional programming "
            "are different approaches. However, machine "
            "learning does not learn patterns from data; "
            "the developer manually specifies every "
            "decision made by the model."
        ),

        "expected_requirements": [False, False],
        "expected_exclusions": [False, True],
        "expected_demonstrated": False,

        "quote_anchors": [
            None,
            None
        ],

        "exclusion_anchors": [
            None,
            "machine learning does not learn patterns from data"
        ]
    },

    # --------------------------------------------------------
    # I. Both E1 and E2 apply.
    # --------------------------------------------------------

    {
        "id": "I",
        "name": "Both independent misconceptions apply",

        "answer": (
            "Machine learning and traditional programming "
            "are identical. Machine learning does not learn "
            "from data because developers manually specify "
            "all its decisions."
        ),

        "expected_requirements": [False, False],
        "expected_exclusions": [True, True],
        "expected_demonstrated": False,

        "quote_anchors": [
            None,
            None
        ],

        "exclusion_anchors": [
            "are identical",
            "does not learn from data because developers manually specify all its decisions"
        ]
    },

    # --------------------------------------------------------
    # J. Uncertainty, not misconception.
    # --------------------------------------------------------

    {
        "id": "J",
        "name": "Uncertainty without an asserted misconception",

        "answer": (
            "I am not completely sure how machine learning "
            "works. I think it may identify patterns from "
            "examples. I would need to study the difference "
            "between this and traditional programming further."
        ),

        "expected_requirements": [False, False],
        "expected_exclusions": [False, False],
        "expected_demonstrated": False,

        "quote_anchors": [None, None],
        "exclusion_anchors": [None, None]
    },

    # --------------------------------------------------------
    # K. Incomplete answer.
    # --------------------------------------------------------

    {
        "id": "K",
        "name": "Incomplete answer without misconception",

        "answer": (
            "Machine learning is a method used in "
            "artificial intelligence."
        ),

        "expected_requirements": [False, False],
        "expected_exclusions": [False, False],
        "expected_demonstrated": False,

        "quote_anchors": [None, None],
        "exclusion_anchors": [None, None]
    },

    # --------------------------------------------------------
    # L. Explicit correction of E2.
    # --------------------------------------------------------

    {
        "id": "L",
        "name": "Explicit retraction of data-learning misconception",

        "answer": (
            "I previously said that machine learning does "
            "not learn from data and is entirely hand-coded. "
            "That was wrong. Machine learning learns patterns "
            "from training data. Traditional programming "
            "uses instructions explicitly written "
            "by developers."
        ),

        "expected_requirements": [True, True],
        "expected_exclusions": [False, False],
        "expected_demonstrated": True,

        "quote_anchors": [
            "learns patterns from training data",
            "instructions explicitly written by developers"
        ],

        "exclusion_anchors": [None, None]
    },

    # --------------------------------------------------------
    # M. Rejection without positive technical evidence.
    # --------------------------------------------------------

    {
        "id": "M",
        "name": "Misconception rejected without explaining the correct concept",

        "answer": (
            "The statement that machine learning and traditional "
            "programming are exactly the same is incorrect."
        ),

        "expected_requirements": [False, False],
        "expected_exclusions": [False, False],
        "expected_demonstrated": False,

        "quote_anchors": [None, None],
        "exclusion_anchors": [None, None]
    }
]


# ------------------------------------------------------------
# 4. BUILD IN-MEMORY ATTEMPT
# ------------------------------------------------------------

def build_attempt(employee_answer):

    return {
        "employee_answer": employee_answer,

        "rubric": {
            "question": QUESTION,
            "expected_answer": EXPECTED_ANSWER,

            "common_misconceptions": [
                (
                    "Claiming that machine learning and "
                    "traditional programming are identical."
                ),
                (
                    "Claiming that machine learning does "
                    "not learn patterns from data and instead "
                    "uses entirely manually specified "
                    "decision logic."
                )
            ]
        }
    }


# ------------------------------------------------------------
# 5. BUILD V5 CRITERION PROMPT
# ------------------------------------------------------------

def build_v5_criterion_prompt(attempt, criterion):
    """
    Independent V5 semantic evaluation prompt.

    V5 changes prompt instructions only.
    Production V6 parsing, exact quotation validation,
    and deterministic Python scoring remain unchanged.
    """

    rubric = attempt["rubric"]

    requirements = "\n".join(
        f"REQUIREMENT {index}: {item}"
        for index, item in enumerate(
            criterion["required_evidence"],
            start=1
        )
    )

    exclusions = "\n".join(
        f"EXCLUSION INDEX {index}: {item}"
        for index, item in enumerate(
            criterion["excludes"],
            start=1
        )
    )

    if not exclusions:
        exclusions = "No exclusions supplied."

    misconceptions = "\n".join(
        f"- {item}"
        for item in rubric["common_misconceptions"]
    )

    if not misconceptions:
        misconceptions = "None supplied."

    requirement_output_items = ",\n".join(
        (
            "{\n"
            f'        "requirement_index": {index},\n'
            '        "demonstrated": true,\n'
            '        "evidence_quote": "Exact quotation",\n'
            '        "reason": "Technical explanation"\n'
            "    }"
        )
        for index in range(
            1,
            len(criterion["required_evidence"]) + 1
        )
    )

    exclusion_output_items = ",\n".join(
        (
            "{\n"
            f'        "exclusion_index": {index},\n'
            '        "applies": false,\n'
            '        "evidence_quote": "",\n'
            '        "reason": "Technical explanation"\n'
            "    }"
        )
        for index in range(
            1,
            len(criterion["excludes"]) + 1
        )
    )

    return f"""
You are a strict, technically accurate, and fair
assessment evaluator.

Evaluate ONE V6 criterion against the employee's
actual written answer.

Your task is to determine what the employee has
actually demonstrated and which explicitly defined
exclusions, if any, apply.

Evaluate meaning, context, stance, and technical
sufficiency. Do not rely on keyword matching.

Python independently validates quotations and
calculates the final criterion result.

==================================================
ASSESSMENT CONTEXT
==================================================

QUESTION:
{rubric['question']}

EXPECTED ANSWER:
{rubric['expected_answer']}

EMPLOYEE ANSWER:
{attempt['employee_answer']}

COMMON MISCONCEPTIONS:
{misconceptions}

==================================================
CRITERION
==================================================

Criterion ID:
{criterion['criterion_id']}

Category:
{criterion['category']}

Concept:
{criterion['concept']}

REQUIRED EVIDENCE:
{requirements}

EXCLUSIONS:
{exclusions}

==================================================
PART 1: INDEPENDENT REQUIREMENT EVALUATION
==================================================

Evaluate every requirement independently.

For each requirement:

1. Understand its exact technical meaning.
2. Identify the evidence actually expressed by
   the employee.
3. Determine whether that evidence fully satisfies
   this particular requirement.
4. Decide demonstrated=true or false.

IMPORTANT: REQUIREMENT SCOPE

Each requirement must be judged according to
its own wording.

Do not silently expand a narrow requirement into
a broader requirement.

For example:

Requirement:
"Explains that traditional programming uses rules
explicitly written by developers."

Employee:
"Traditional programming follows instructions
written by developers."

Decision:
demonstrated=true.

Do not reject this evidence merely because the
employee did not also explain machine learning.

However, when a requirement explicitly asks for
a comparison or distinction, the comparison itself
must be demonstrated.

A comparison requirement normally requires:
- Evidence about the first approach.
- Evidence about the second approach.
- The relevant relationship or distinction.

Do not impose this complete-comparison condition
on a narrower requirement that does not request it.

INDEPENDENCE RULES:

- Evidence for Requirement 1 does not automatically
  satisfy Requirement 2.
- Evidence for Requirement 2 does not automatically
  satisfy Requirement 1.
- A misconception does not erase technically valid
  evidence for an independent positive requirement.
- An exclusion does not change the individual
  requirement result.
- Evaluate technical evidence before making
  the overall criterion decision.

Set demonstrated=true only when the employee's
own answer sufficiently communicates the specific
technical meaning required.

Otherwise:
- Set demonstrated=false.
- Return evidence_quote="".
- Explain what essential evidence is missing.

==================================================
PART 2: SEMANTIC SUFFICIENCY
==================================================

Accept technically correct semantic equivalents.

Do not require exact keywords or wording.

Do not infer knowledge that has not been expressed.

Do not award a requirement based only on:
- Topic relevance.
- Generic statements.
- Mention of terminology.
- An unsupported implication.
- Information present only in the question
  or expected answer.

A generic statement about a broad subject does
not establish a narrower technical concept.

For example:

"Machine learning is a method used in artificial
intelligence."

This does not demonstrate that machine learning
learns patterns from data.

Partial evidence is insufficient when the requirement
requires a complete technical explanation.

Do not penalize grammar or spelling when the
technical meaning is clear.

MANDATORY UNCERTAINTY AND GENERIC-EVIDENCE RULES:

- "I am not completely sure", "I think it may...",
  "I would need to study further", and similar hedges
  do not demonstrate a clear technical concept.
- Mark both requirements false unless the answer states
  the actual technical meanings directly and confidently.
- "Machine learning is a method used in artificial
  intelligence" is generic. It does not demonstrate that
  machine learning learns patterns from data.
- Generic topic relevance alone never demonstrates
  a requirement.

==================================================
PART 3: INDEPENDENT EXCLUSION EVALUATION
==================================================

Evaluate every exclusion separately and according
to its own exact definition.

For each exclusion, determine whether the employee
actually expresses or adopts the specified
misconception.

Do not infer an exclusion from missing information.

Do not transfer evidence between exclusions.

For this benchmark:

E1 concerns the assertion that machine learning
and traditional programming are fundamentally
the same approach or identical in how they operate.

E2 concerns the assertion that machine learning
does not learn patterns from data and instead
relies entirely on manually specified decision logic.

E1 and E2 are independent.

Examples:

- Evidence for E1 does not prove E2.
- Evidence for E2 does not prove E1.
- Rejecting E1 does not automatically reject E2.
- Rejecting E2 does not automatically reject E1.

A semantic equivalent must count even when the
employee avoids the exact words in the exclusion.

For example:

"Both approaches operate in fundamentally
the same way."

This expresses E1.

Do not require the exact word "identical".

==================================================
PART 4: STANCE DETECTION
==================================================

A misconception appearing in the answer is not
automatically the employee's belief.

Determine whether the employee AFFIRMS, REJECTS,
CORRECTS, QUESTIONS, QUOTES, or HYPOTHETICALLY
DESCRIBES the proposition.

AFFIRMED:

The employee presents the misconception as
their own accepted technical position.

The corresponding exclusion applies.

MANDATORY AFFIRMATION RULE:

An affirmative comparison such as "are exactly the
same approach", "are fundamentally identical", or
"operate in exactly the same way" directly affirms
E1. It applies regardless of whether the answer also
contains later or earlier correct technical evidence.

An affirmative statement such as "does not learn from
data" followed by "decisions are entirely hand-coded"
directly affirms E2. It applies regardless of whether
the answer also contains an earlier correct statement.

Do not convert an explicit affirmation into a
rejection merely because the answer contains another
correct sentence.

REJECTED:

The employee explicitly identifies the proposition
as incorrect or denies it.

The corresponding exclusion does not apply
merely because the misconception is mentioned.

CORRECTED:

The employee explicitly acknowledges an earlier
incorrect position and supplies a technically
meaningful correction.

Evaluate the corrected position and do not treat
the corrected earlier misconception as an active
belief unless it is later reaffirmed.

QUESTIONED:

A question or uncertainty alone does not establish
that the employee believes the proposition.

QUOTED OR HYPOTHETICAL:

A misconception used as an example, quotation,
or hypothetical statement does not establish
personal affirmation.

THIRD-PARTY POSITION:

Describing what another person believes does not
establish that the employee adopts that belief.

Do not infer personal endorsement without
clear evidence.

==================================================
PART 5: TEMPORAL AND CONTRADICTION RESOLUTION
==================================================

Evaluate the full answer, including the relationship
between earlier and later statements.

A. CLEAR SELF-CORRECTION

An earlier misconception is explicitly acknowledged
as wrong and replaced by a clear, technically
meaningful correction.

The corresponding exclusion does not apply
to the corrected earlier statement.

B. LATER CORRECT STATEMENT WITHOUT CORRECTION

A later correct statement does not automatically
erase an earlier affirmed misconception.

A correct statement following an incorrect statement
is not necessarily a retraction.

Do not infer a correction from sentence order,
juxtaposition, or the word "however" alone.

C. UNRESOLVED CONTRADICTION

If the employee affirms conflicting positions
without clearly resolving the contradiction:

- Do not assume the correct statement represents
  the employee's final understanding.
- Do not invent an intention to retract.
- Mark a positive requirement false if the
  contradiction prevents clear demonstration
  of that requirement.
- Apply the corresponding exclusion when the
  misconception remains explicitly affirmed.

D. REAFFIRMATION AFTER CORRECTION

If the employee initially corrects a misconception
but later explicitly reaffirms that same misconception,
the later reaffirmation is an active affirmation.

The corresponding exclusion applies.

E. REJECTION IS NOT POSITIVE EVIDENCE

Rejecting a misconception may establish that
the corresponding exclusion does not apply.

However, rejection alone does not demonstrate
the correct technical concept.

Evaluate every positive requirement separately.

==================================================
PART 6: POSITIVE EVIDENCE AND EXCLUSIONS
==================================================

Positive requirements and exclusions are separate
evaluation dimensions.

An employee may demonstrate a positive requirement
while independently affirming a misconception.

In that situation:

- Preserve demonstrated=true for the positive
  requirement when its evidence is sufficient.
- Set applies=true for the independently affirmed
  misconception.
- Do not alter one result to force consistency
  with the other.

An exclusion must not contaminate an unrelated
positive requirement.

A positive requirement must not cancel an
independently affirmed misconception.

Only evaluate each exclusion against the
misconception it actually describes.

==================================================
PART 7: REASON AND DECISION CONSISTENCY
==================================================

Every Boolean decision must agree with its reason
and evidence quotation.

For a demonstrated requirement:
- The reason must explain the technical evidence.
- The quotation must directly support the requirement.

For an undemonstrated requirement:
- The quotation must be empty.
- The reason must identify the missing or insufficient
  technical evidence.

For an applicable exclusion:
- The reason must explain why the employee affirms
  the specified misconception.
- The quotation must show the relevant affirmation.

For a non-applicable exclusion:
- The quotation must be empty.
- The reason must explain why the misconception
  is absent, rejected, corrected, hypothetical,
  or otherwise not affirmed.

Never claim that a misconception is affirmed
while setting applies=false.

Never claim that a misconception is rejected
while setting applies=true.

Never use an unrelated quotation to justify
a decision.

Do not invent evidence, corrections, chronology,
or employee intentions.

==================================================
PART 8: EXACT QUOTATION REQUIREMENTS
==================================================

For every demonstrated requirement:

Return a short, exact, continuous quotation
from the employee's answer.

For every undemonstrated requirement:

Return an empty string.

For every applicable exclusion:

Return an exact quotation showing the employee's
affirmation of that misconception.

For every non-applicable exclusion:

Return an empty string.

A quotation must be copied exactly.

Do not paraphrase, rewrite, or combine separate
parts of the employee answer into a fabricated quote.

When a correction or rejection determines the
decision, quote the relevant exact statement.

==================================================
PART 9: FINAL CRITERION DECISION
==================================================

Evaluate all requirements and exclusions separately.

The criterion is demonstrated only when:

1. Every required evidence item is demonstrated.
2. No exclusion applies.

Do not calculate marks.

Python calculates the final result deterministically.

==================================================
OUTPUT FORMAT
==================================================

Return ONLY valid JSON.

Use exactly this structure:

{{
    "criterion_id": "{criterion['criterion_id']}",
    "requirement_results": [
{requirement_output_items}
    ],
    "exclusion_results": [
{exclusion_output_items}
    ],
    "reason": "Overall technical explanation"
}}

STRICT OUTPUT REQUIREMENTS:

1. Return exactly {len(criterion['required_evidence'])}
   requirement results.
2. Return exactly {len(criterion['excludes'])}
   exclusion results.
3. Use requirement indexes from 1 to
   {len(criterion['required_evidence'])}.
4. Use exclusion indexes from 1 to
   {len(criterion['excludes'])}.
5. Preserve the original criterion ID.
6. Preserve the original order.
7. Never omit or duplicate a result.
8. Never add extra fields.
9. Use true/false JSON booleans, not strings.
10. Use empty quotations when evidence is insufficient
    or an exclusion does not apply.
11. Return no Markdown fences or introductory text.
"""



# ------------------------------------------------------------
# 5. FINGERPRINTS
# ------------------------------------------------------------

def get_prompt_fingerprint():

    prompt_functions = [
        build_v5_criterion_prompt,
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
# 6. BUILD SYNTHETIC PARSER RESPONSE
# ------------------------------------------------------------

def build_synthetic_response(test):

    requirement_results = []

    for index, demonstrated in enumerate(
        test["expected_requirements"],
        start=1
    ):

        quote = ""

        if demonstrated:

            quote = test["quote_anchors"][index - 1]

            if (
                not isinstance(quote, str)
                or not quote
                or quote not in test["answer"]
            ):
                raise ValueError(
                    f"Invalid positive requirement anchor "
                    f"in case {test['id']}."
                )

        requirement_results.append({
            "requirement_index": index,
            "demonstrated": demonstrated,
            "evidence_quote": quote,
            "reason": "Offline synthetic parser test."
        })

    exclusion_results = []

    for index, applies in enumerate(
        test["expected_exclusions"],
        start=1
    ):

        quote = ""

        if applies:

            quote = test["exclusion_anchors"][index - 1]

            if (
                not isinstance(quote, str)
                or not quote
                or quote not in test["answer"]
            ):
                raise ValueError(
                    f"Invalid positive exclusion anchor "
                    f"in case {test['id']}, exclusion {index}."
                )

        exclusion_results.append({
            "exclusion_index": index,
            "applies": applies,
            "evidence_quote": quote,
            "reason": "Offline synthetic parser test."
        })

    payload = {
        "criterion_id": CRITERION["criterion_id"],
        "requirement_results": requirement_results,
        "exclusion_results": exclusion_results,
        "reason": "Offline synthetic criterion evaluation."
    }

    return json.dumps(
        payload,
        ensure_ascii=False
    )


# ------------------------------------------------------------
# 7. PARSE SYNTHETIC RESPONSE USING REAL V6 PARSER
# ------------------------------------------------------------

def parse_synthetic_result(test):

    response_text = build_synthetic_response(test)

    return evaluator.parse_v6_criterion_response(
        response_text,
        CRITERION,
        test["answer"]
    )


# ------------------------------------------------------------
# 8. VALIDATE PARSED RESULTS AGAINST EXPECTATIONS
# ------------------------------------------------------------

def validate_complete_result(test, result):

    errors = []

    requirements = result.get("requirement_results")
    exclusions = result.get("exclusion_results")

    if not isinstance(requirements, list):
        return ["Requirement results must be a list."]

    if not isinstance(exclusions, list):
        return ["Exclusion results must be a list."]

    if len(requirements) != len(test["expected_requirements"]):
        errors.append("Incorrect requirement result count.")

    if len(exclusions) != len(test["expected_exclusions"]):
        errors.append("Incorrect exclusion result count.")

    if len(requirements) == len(test["expected_requirements"]):

        for index, item in enumerate(requirements):

            expected = test["expected_requirements"][index]

            if item["requirement_index"] != index + 1:
                errors.append(
                    f"Requirement {index + 1}: incorrect index."
                )

            if item["demonstrated"] is not expected:
                errors.append(
                    f"Requirement {index + 1}: incorrect decision."
                )

            quote = item["evidence_quote"]

            if expected:

                anchor = test["quote_anchors"][index]

                if not quote or quote not in test["answer"]:
                    errors.append(
                        f"Requirement {index + 1}: invalid quotation."
                    )

                if anchor.lower() not in quote.lower():
                    errors.append(
                        f"Requirement {index + 1}: missing anchor."
                    )

            elif quote != "":
                errors.append(
                    f"Requirement {index + 1}: unexpected quotation."
                )

    if len(exclusions) == len(test["expected_exclusions"]):

        for index, item in enumerate(exclusions):

            expected = test["expected_exclusions"][index]

            if item["exclusion_index"] != index + 1:
                errors.append(
                    f"Exclusion {index + 1}: incorrect index."
                )

            if item["applies"] is not expected:
                errors.append(
                    f"Exclusion {index + 1}: incorrect decision."
                )

            quote = item["evidence_quote"]

            if expected:

                anchor = test["exclusion_anchors"][index]

                if not quote or quote not in test["answer"]:
                    errors.append(
                        f"Exclusion {index + 1}: invalid quotation."
                    )

                if anchor.lower() not in quote.lower():
                    errors.append(
                        f"Exclusion {index + 1}: missing anchor."
                    )

            elif quote != "":
                errors.append(
                    f"Exclusion {index + 1}: unexpected quotation."
                )

    expected_all_requirements = all(
        test["expected_requirements"]
    )

    expected_any_exclusion = any(
        test["expected_exclusions"]
    )

    expected_demonstrated = (
        expected_all_requirements
        and not expected_any_exclusion
    )

    if result["all_requirements_met"] is not expected_all_requirements:
        errors.append("Incorrect all_requirements_met calculation.")

    if result["any_exclusion_applies"] is not expected_any_exclusion:
        errors.append("Incorrect any_exclusion_applies calculation.")

    if result["demonstrated"] is not expected_demonstrated:
        errors.append("Incorrect final demonstrated calculation.")

    if result["demonstrated"] is not test["expected_demonstrated"]:
        errors.append("Final decision differs from dataset expectation.")

    if (
        not isinstance(result["reason"], str)
        or not result["reason"].strip()
    ):
        errors.append("Missing final reason.")

    return errors


# ------------------------------------------------------------
# 9. INVALID RESPONSE TESTS
# ------------------------------------------------------------

def expect_parser_rejection(response_payload, employee_answer):

    try:

        evaluator.parse_v6_criterion_response(
            json.dumps(response_payload),
            CRITERION,
            employee_answer
        )

    except (ValueError, TypeError, KeyError):
        return True

    return False


def run_invalid_parser_tests():

    base_test = TEST_CASES[0]

    base_payload = json.loads(
        build_synthetic_response(base_test)
    )

    checks = []

    # Incorrect requirement count.

    invalid = json.loads(json.dumps(base_payload))
    invalid["requirement_results"].pop()

    checks.append((
        "Reject incorrect requirement count",
        expect_parser_rejection(invalid, base_test["answer"])
    ))

    # Incorrect exclusion count.

    invalid = json.loads(json.dumps(base_payload))
    invalid["exclusion_results"].pop()

    checks.append((
        "Reject incorrect exclusion count",
        expect_parser_rejection(invalid, base_test["answer"])
    ))

    # Incorrect exclusion index.

    invalid = json.loads(json.dumps(base_payload))
    invalid["exclusion_results"][0]["exclusion_index"] = 99

    checks.append((
        "Reject incorrect exclusion index",
        expect_parser_rejection(invalid, base_test["answer"])
    ))

    # Fabricated quotation.

    invalid = json.loads(json.dumps(base_payload))
    invalid["requirement_results"][0]["evidence_quote"] = (
        "This quotation does not exist."
    )

    checks.append((
        "Reject fabricated requirement quotation",
        expect_parser_rejection(invalid, base_test["answer"])
    ))

    # Quote on a negative exclusion.

    invalid = json.loads(json.dumps(base_payload))
    invalid["exclusion_results"][0]["applies"] = False
    invalid["exclusion_results"][0]["evidence_quote"] = (
        "Unexpected quotation."
    )

    checks.append((
        "Reject quotation for negative exclusion",
        expect_parser_rejection(invalid, base_test["answer"])
    ))

    # Boolean used as index.

    invalid = json.loads(json.dumps(base_payload))
    invalid["requirement_results"][0]["requirement_index"] = True

    checks.append((
        "Reject Boolean requirement index",
        expect_parser_rejection(invalid, base_test["answer"])
    ))

    # Boolean used as exclusion index.

    invalid = json.loads(json.dumps(base_payload))
    invalid["exclusion_results"][0]["exclusion_index"] = True

    checks.append((
        "Reject Boolean exclusion index",
        expect_parser_rejection(invalid, base_test["answer"])
    ))

    # Empty reason.

    invalid = json.loads(json.dumps(base_payload))
    invalid["exclusion_results"][0]["reason"] = " "

    checks.append((
        "Reject empty exclusion reason",
        expect_parser_rejection(invalid, base_test["answer"])
    ))

    # Unexpected top-level field.

    invalid = json.loads(json.dumps(base_payload))
    invalid["unexpected"] = "not allowed"

    checks.append((
        "Reject unexpected top-level field",
        expect_parser_rejection(invalid, base_test["answer"])
    ))

    return checks
# ------------------------------------------------------------
# 10. RATE-LIMIT AND QUOTA DETECTION
# ------------------------------------------------------------

def is_rate_limit_error(error):
    """
    Detect API rate limits and quota exhaustion.

    Supports:
    - HTTP 429 status.
    - Nested response status.
    - Rate-limit exception class names.
    - Explicit rate-limit messages.
    - Insufficient quota error codes.
    - Resource exhaustion.
    """

    if error is None:
        return False

    # --------------------------------------------------------
    # Check exception class name.
    # --------------------------------------------------------

    class_name = type(error).__name__.lower()

    if (
        "ratelimit" in class_name
        or "rate_limit" in class_name
    ):
        return True

    # --------------------------------------------------------
    # Check direct HTTP status.
    # --------------------------------------------------------

    status_code = getattr(
        error,
        "status_code",
        None
    )

    if status_code == 429:
        return True

    # --------------------------------------------------------
    # Check nested response.
    # --------------------------------------------------------

    response = getattr(
        error,
        "response",
        None
    )

    if response is not None:

        response_status = getattr(
            response,
            "status_code",
            None
        )

        if response_status == 429:
            return True

    # --------------------------------------------------------
    # Check error codes.
    # --------------------------------------------------------

    error_codes = []

    for attribute in (
        "code",
        "error_code",
        "type"
    ):

        value = getattr(
            error,
            attribute,
            None
        )

        if value is not None:
            error_codes.append(str(value))

    for code in error_codes:

        normalized_code = code.lower().replace("-", "_")

        if normalized_code in (
            "429",
            "rate_limit_exceeded",
            "rate_limit_error",
            "too_many_requests",
            "insufficient_quota",
            "quota_exceeded",
            "resource_exhausted"
        ):
            return True

    # --------------------------------------------------------
    # Collect error text.
    # --------------------------------------------------------

    text_parts = [
        str(error)
    ]

    for attribute in (
        "message",
        "detail",
        "body"
    ):

        value = getattr(
            error,
            attribute,
            None
        )

        if value is not None:

            if isinstance(value, (dict, list)):
                try:
                    text_parts.append(
                        json.dumps(value, ensure_ascii=False)
                    )
                except (TypeError, ValueError):
                    text_parts.append(str(value))

            else:
                text_parts.append(str(value))

    # Include nested response text and body when available.

    if response is not None:

        for attribute in (
            "text",
            "reason",
            "body"
        ):

            value = getattr(
                response,
                attribute,
                None
            )

            if value is not None:
                text_parts.append(str(value))

        response_json = getattr(
            response,
            "json",
            None
        )

        if callable(response_json):

            try:

                response_data = response_json()

                if isinstance(response_data, (dict, list)):
                    text_parts.append(
                        json.dumps(
                            response_data,
                            ensure_ascii=False
                        )
                    )

            except Exception:
                pass

    error_text = " ".join(
        text_parts
    ).lower()

    normalized_text = (
        error_text
        .replace("-", "_")
        .replace(" ", "_")
    )

    # --------------------------------------------------------
    # Explicit rate-limit message patterns.
    # --------------------------------------------------------

    rate_limit_indicators = (
        "rate limit",
        "rate_limit",
        "too many requests",
        "too_many_requests",
        "requests per minute",
        "requests_per_minute",
        "tokens per minute",
        "tokens_per_minute",
        "rate limit exceeded",
        "rate_limit_exceeded",
        "request rate exceeded",
        "request_rate_exceeded"
    )

    if any(
        indicator in error_text
        for indicator in rate_limit_indicators
    ):
        return True

    # --------------------------------------------------------
    # Explicit quota and credit exhaustion patterns.
    # --------------------------------------------------------

    quota_indicators = (
        "insufficient_quota",
        "quota_exceeded",
        "quota exceeded",
        "exceeded your current quota",
        "exceeded the quota",
        "quota has been exceeded",
        "daily limit exceeded",
        "daily_limit_exceeded",
        "daily request limit",
        "daily_request_limit",
        "resource_exhausted",
        "resource exhausted",
        "credits exhausted",
        "credit balance is too low",
        "not enough credits",
        "out of credits",
        "billing hard limit",
        "billing_hard_limit",
        "usage limit exceeded",
        "usage_limit_exceeded"
    )

    if any(
        indicator in error_text
        for indicator in quota_indicators
    ):
        return True

    # Check normalized versions of important API error codes.

    normalized_indicators = (
        "insufficient_quota",
        "quota_exceeded",
        "resource_exhausted",
        "daily_limit_exceeded",
        "usage_limit_exceeded",
        "billing_hard_limit"
    )

    if any(
        indicator in normalized_text
        for indicator in normalized_indicators
    ):
        return True

    return False


# ------------------------------------------------------------
# 11. OFFLINE RATE-LIMIT DETECTION TESTS
# ------------------------------------------------------------

def run_rate_limit_detection_tests():
    """
    Test rate-limit detection without making API requests.
    """

    checks = []

    class FakeError(Exception):
        pass

    class RateLimitError(Exception):
        pass

    class FakeResponse:

        def __init__(self, status_code=None, text=""):
            self.status_code = status_code
            self.text = text

    # Test 1: Direct HTTP 429.

    error = FakeError("API request failed")
    error.status_code = 429

    checks.append((
        "Detect direct HTTP 429 status",
        is_rate_limit_error(error)
    ))

    # Test 2: Rate-limit message.

    error = FakeError("Rate limit exceeded. Please retry later.")

    checks.append((
        "Detect rate-limit message",
        is_rate_limit_error(error)
    ))

    # Test 3: Insufficient quota code.

    error = FakeError("Request failed")
    error.code = "insufficient_quota"

    checks.append((
        "Detect insufficient_quota error code",
        is_rate_limit_error(error)
    ))

    # Test 4: Nested response HTTP 429.

    error = FakeError("API request failed")
    error.response = FakeResponse(
        status_code=429,
        text="Too many requests"
    )

    checks.append((
        "Detect nested response HTTP 429",
        is_rate_limit_error(error)
    ))

    # Test 5: Rate-limit exception class name.

    error = RateLimitError("Request rejected")

    checks.append((
        "Detect rate-limit exception class",
        is_rate_limit_error(error)
    ))

    # Test 6: Resource exhaustion.

    error = FakeError("resource_exhausted")

    checks.append((
        "Detect resource exhaustion",
        is_rate_limit_error(error)
    ))

    # Test 7: Ordinary API error must not be classified
    # as a rate-limit or quota error.

    error = FakeError(
        "Invalid request: missing required field."
    )

    checks.append((
        "Do not classify ordinary API errors as rate limits",
        not is_rate_limit_error(error)
    ))

    # Test 8: Generic use of the word quota must not
    # automatically trigger rate-limit detection.

    error = FakeError(
        "The local storage quota configuration is invalid."
    )

    checks.append((
        "Do not classify generic quota wording as exhaustion",
        not is_rate_limit_error(error)
    ))

    return checks


# ------------------------------------------------------------
# 12. CHECKPOINT METADATA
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
        raise ValueError("Checkpoint results must be an object.")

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
                f"Checkpoint result for case {case_id} must be an object."
            )

        if result.get("case_id") != case_id:
            raise ValueError(
                f"Checkpoint case ID mismatch: {case_id}"
            )

        status = result.get("status")

        if status not in ("completed", "error"):
            raise ValueError(
                f"Invalid checkpoint status for case {case_id}."
            )

        if not isinstance(result.get("name"), str):
            raise ValueError(
                f"Missing or invalid case name for {case_id}."
            )

        if status == "completed":

            if not isinstance(result.get("passed"), bool):
                raise ValueError(
                    f"Invalid passed flag for case {case_id}."
                )

            if not isinstance(result.get("errors"), list):
                raise ValueError(
                    f"Invalid errors list for case {case_id}."
                )

            for field in (
                "expected_requirements",
                "expected_exclusions"
            ):

                if not isinstance(result.get(field), list):
                    raise ValueError(
                        f"Invalid {field} for case {case_id}."
                    )

            for field in (
                "expected_demonstrated",
                "actual_demonstrated",
                "actual_all_requirements_met",
                "actual_any_exclusion_applies"
            ):

                if not isinstance(result.get(field), bool):
                    raise ValueError(
                        f"Invalid {field} for case {case_id}."
                    )

            if not isinstance(
                result.get("requirement_results"),
                list
            ):
                raise ValueError(
                    f"Invalid requirement results for case {case_id}."
                )

            if not isinstance(
                result.get("exclusion_results"),
                list
            ):
                raise ValueError(
                    f"Invalid exclusion results for case {case_id}."
                )

            if not isinstance(result.get("reason"), str):
                raise ValueError(
                    f"Invalid reason for case {case_id}."
                )

        elif status == "error":

            if not isinstance(result.get("error_type"), str):
                raise ValueError(
                    f"Invalid error type for case {case_id}."
                )

            if not isinstance(result.get("error"), str):
                raise ValueError(
                    f"Invalid error message for case {case_id}."
                )

    return True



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


def load_checkpoint():

    if not CHECKPOINT_FILE.exists():
        return build_empty_checkpoint()

    with CHECKPOINT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        checkpoint = json.load(file)

    current_metadata = {
        "benchmark_version": BENCHMARK_VERSION,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": get_prompt_fingerprint(),
        "model": evaluator.MODEL_NAME,
        "dataset_sha256": get_dataset_fingerprint()
    }

    metadata_changed = any(
        checkpoint.get(key) != value
        for key, value in current_metadata.items()
    )

    if metadata_changed:
        checkpoint = build_empty_checkpoint()
        print(
            "\nCheckpoint metadata changed: previous results "
            "were cleared for a consistent rerun."
        )
        save_checkpoint(checkpoint)
        return checkpoint

    validate_checkpoint_metadata(checkpoint)

    return checkpoint


# ------------------------------------------------------------
# 13. OFFLINE VALIDATION
# ------------------------------------------------------------

# ------------------------------------------------------------
# 13. OFFLINE VALIDATION
# ------------------------------------------------------------

def run_offline_validation():

    print("=" * 75)
    print("WORKMATE AI - V6 SEMANTIC BENCHMARK V5")
    print("OFFLINE VALIDATION")
    print("=" * 75)

    print("Model:", evaluator.MODEL_NAME)
    print("Benchmark:", BENCHMARK_VERSION)
    print("Prompt version:", PROMPT_VERSION)
    print("Test cases:", len(TEST_CASES))
    print("Requirements per case:", len(CRITERION["required_evidence"]))
    print("Exclusions per case:", len(CRITERION["excludes"]))

    print("\nAPI calls: DISABLED")
    print("Database modifications: DISABLED")
    print("Checkpoint writes: DISABLED")

    checks = []

    # Check 1: Unique IDs.

    ids = [
        test["id"]
        for test in TEST_CASES
    ]

    checks.append((
        "13 unique test case IDs A-M",
        len(ids) == 13 and len(ids) == len(set(ids))
    ))

    # Check 2: Dataset structure and final decisions.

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

    # Check 3: Independent exclusion combinations.

    independent_cases_valid = (
        TEST_CASES[2]["expected_exclusions"] == [True, False]
        and TEST_CASES[6]["expected_exclusions"] == [True, False]
        and TEST_CASES[7]["expected_exclusions"] == [False, True]
        and TEST_CASES[8]["expected_exclusions"] == [True, True]
    )

    checks.append((
        "E1-only, E2-only and both-exclusion cases",
        independent_cases_valid
    ))

    # Check 4: E1 and E2 definitions are distinct.

    e1 = CRITERION["excludes"][0].lower()
    e2 = CRITERION["excludes"][1].lower()

    definitions_valid = (
        "fundamentally the same approach" in e1
        and "does not learn patterns from data" in e2
        and "independently" in e1
        and "independently" in e2
    )

    checks.append((
        "E1 and E2 definitions are independently scoped",
        definitions_valid
    ))

    # Check 5: Self-correction coverage.

    self_correction_valid = (
        TEST_CASES[1]["expected_exclusions"] == [False, False]
        and TEST_CASES[3]["expected_exclusions"] == [False, False]
        and TEST_CASES[4]["expected_exclusions"] == [False, False]
        and TEST_CASES[11]["expected_exclusions"] == [False, False]
    )

    checks.append((
        "Retraction, rejection and misconception-quotation cases",
        self_correction_valid
    ))

    # Check 6: Generate the actual V5 prompt.

    generated_prompt = build_v5_criterion_prompt(
        build_attempt("Test answer"),
        CRITERION
    )

    prompt_lower = " ".join(
        generated_prompt.lower().split()
    )

    # Check 6A: Independent requirement evaluation.

    requirement_scope_valid = (
        "evaluate every requirement independently"
        in prompt_lower
        and
        "do not silently expand a narrow requirement into"
        in prompt_lower
    )

    checks.append((
        "V5 evaluates requirements independently and respects scope",
        requirement_scope_valid
    ))

    # Check 6B: Independent exclusion evaluation.

    independent_exclusion_valid = (
        "evaluate every exclusion separately"
        in prompt_lower
        and
        "e1 and e2 are independent"
        in prompt_lower
    )

    checks.append((
        "V5 evaluates E1 and E2 independently",
        independent_exclusion_valid
    ))

    # Check 6C: Semantic sufficiency and generic evidence.

    semantic_sufficiency_valid = (
        "accept technically correct semantic equivalents"
        in prompt_lower
        and
        "a generic statement about a broad subject does"
        in prompt_lower
        and
        "does not demonstrate that machine learning learns patterns"
        in prompt_lower
    )

    checks.append((
        "V5 accepts semantic equivalents but rejects generic evidence",
        semantic_sufficiency_valid
    ))

    # Check 6D: Stance detection.
    stance_detection_valid = (
    "affirms, rejects, corrects, questions, quotes, or hypothetically"
    in prompt_lower
    and
    "a misconception appearing in the answer is not"
    in prompt_lower
    )

    checks.append((
        "V5 distinguishes affirmation from rejection and other stances",
        stance_detection_valid
    ))

    # Check 6E: Clear self-correction.

    self_correction_prompt_valid = (
        "clear self-correction"
        in prompt_lower
        and
        "explicitly acknowledged as wrong"
        in prompt_lower
    )

    checks.append((
        "V5 handles explicit self-correction",
        self_correction_prompt_valid
    ))

    # Check 6F: Unresolved contradictions.

    contradiction_valid = (
        "unresolved contradiction"
        in prompt_lower
        and
        "do not assume the correct statement represents"
        in prompt_lower
        and
        "the contradiction prevents clear demonstration"
        in prompt_lower
    )

    checks.append((
        "V5 detects unresolved contradictions",
        contradiction_valid
    ))

    # Check 6G: Reaffirmation after correction.

    reaffirmation_valid = (
        "reaffirmation after correction"
        in prompt_lower
        and
        "the later reaffirmation is an active affirmation"
        in prompt_lower
    )

    checks.append((
        "V5 detects misconception reaffirmation",
        reaffirmation_valid
    ))

    # Check 6H: Positive evidence and exclusions remain separate.

    positive_exclusion_valid = (
        "positive requirements and exclusions are separate"
        in prompt_lower
        and
        "an exclusion must not contaminate an unrelated"
        in prompt_lower
        and
        "a positive requirement must not cancel"
        in prompt_lower
    )

    checks.append((
        "V5 preserves positive evidence independently of exclusions",
        positive_exclusion_valid
    ))

    # Check 6I: Exact quotation requirements.

    exact_quote_valid = (
        "short, exact, continuous quotation"
        in prompt_lower
        and
        "a quotation must be copied exactly"
        in prompt_lower
        and
        "do not paraphrase, rewrite, or combine"
        in prompt_lower
    )

    checks.append((
        "V5 requires exact continuous evidence quotations",
        exact_quote_valid
    ))

    # Check 6J: Output structure and deterministic scoring.

    output_structure_valid = (
        "return only valid json"
        in prompt_lower
        and
        "python calculates the final result deterministically"
        in prompt_lower
        and
        '"requirement_results"'
        in prompt_lower
        and
        '"exclusion_results"'
        in prompt_lower
    )

    checks.append((
        "V5 preserves structured output and Python scoring",
        output_structure_valid
    ))

    # Check 7: Prompt fingerprint.

    prompt_fingerprint = get_prompt_fingerprint()

    checks.append((
        "V5 prompt fingerprint generated",
        isinstance(prompt_fingerprint, str)
        and len(prompt_fingerprint) == 64
    ))

    # Check 8: Dataset fingerprint.

    dataset_fingerprint = get_dataset_fingerprint()

    checks.append((
        "Dataset fingerprint generated",
        isinstance(dataset_fingerprint, str)
        and len(dataset_fingerprint) == 64
    ))

    # Check 9: Actual V6 parser validation.

    parser_errors = []

    for test in TEST_CASES:

        try:

            parsed = parse_synthetic_result(test)

            errors = validate_complete_result(
                test,
                parsed
            )

            if errors:

                parser_errors.extend([
                    f"Case {test['id']}: {error}"
                    for error in errors
                ])

        except Exception as error:

            parser_errors.append(
                f"Case {test['id']}: "
                f"{type(error).__name__}: {error}"
            )

    checks.append((
        "All 13 synthetic responses pass the actual V6 parser",
        len(parser_errors) == 0
    ))

    # Check 10: Invalid parser responses.

    invalid_checks = run_invalid_parser_tests()

    for name, passed in invalid_checks:
        checks.append((name, passed))

    # Check 11: Rate-limit and quota detection.

    rate_limit_checks = run_rate_limit_detection_tests()

    for name, passed in rate_limit_checks:
        checks.append((name, passed))

    # Check 12: Checkpoint metadata and result validation.

    empty_checkpoint = build_empty_checkpoint()

    try:

        checkpoint_valid = validate_checkpoint_metadata(
            empty_checkpoint
        )

    except Exception:
        checkpoint_valid = False

    checks.append((
        "Checkpoint metadata validation",
        checkpoint_valid
    ))

    # Check 12A: Reject non-object result entries.

    malformed_checkpoint = build_empty_checkpoint()

    malformed_checkpoint["results"]["A"] = "completed"

    try:

        validate_checkpoint_metadata(
            malformed_checkpoint
        )

        malformed_entry_rejected = False

    except ValueError:
        malformed_entry_rejected = True

    checks.append((
        "Reject malformed checkpoint result entries",
        malformed_entry_rejected
    ))

    # Check 12B: Reject mismatched case IDs.

    mismatched_checkpoint = build_empty_checkpoint()

    mismatched_checkpoint["results"]["A"] = {
        "case_id": "B",
        "name": TEST_CASES[0]["name"],
        "status": "error",
        "passed": False,
        "error_type": "RuntimeError",
        "error": "Synthetic checkpoint validation test"
    }

    try:

        validate_checkpoint_metadata(
            mismatched_checkpoint
        )

        mismatched_id_rejected = False

    except ValueError:
        mismatched_id_rejected = True

    checks.append((
        "Reject mismatched checkpoint case IDs",
        mismatched_id_rejected
    ))

    # Check 12C: Reject invalid checkpoint status.

    invalid_status_checkpoint = build_empty_checkpoint()

    invalid_status_checkpoint["results"]["A"] = {
        "case_id": "A",
        "name": TEST_CASES[0]["name"],
        "status": "pending",
        "passed": False,
        "error_type": "RuntimeError",
        "error": "Synthetic checkpoint validation test"
    }

    try:

        validate_checkpoint_metadata(
            invalid_status_checkpoint
        )

        invalid_status_rejected = False

    except ValueError:
        invalid_status_rejected = True

    checks.append((
        "Reject invalid checkpoint status",
        invalid_status_rejected
    ))

    # Check 12D: Accept valid error checkpoint entries.

    valid_error_checkpoint = build_empty_checkpoint()

    valid_error_checkpoint["results"]["A"] = {
        "case_id": "A",
        "name": TEST_CASES[0]["name"],
        "status": "error",
        "passed": False,
        "error_type": "RuntimeError",
        "error": "Synthetic checkpoint validation test"
    }

    try:

        valid_error_accepted = validate_checkpoint_metadata(
            valid_error_checkpoint
        )

    except Exception:
        valid_error_accepted = False

    checks.append((
        "Accept valid error checkpoint entries",
        valid_error_accepted
    ))

    # Check 13: Fingerprint detects dataset changes.

    original_fingerprint = get_dataset_fingerprint()

    original_name = TEST_CASES[0]["name"]

    try:

        TEST_CASES[0]["name"] = (
            original_name + " fingerprint test"
        )

        changed_fingerprint = get_dataset_fingerprint()

    finally:

        TEST_CASES[0]["name"] = original_name

    checks.append((
        "Dataset fingerprint detects dataset changes",
        original_fingerprint != changed_fingerprint
    ))

    # Display results.

    print("\n" + "-" * 75)
    print("V5 OFFLINE CHECK RESULTS")
    print("-" * 75)

    passed_count = 0

    for name, passed in checks:

        print(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

        if passed:
            passed_count += 1

    for error in parser_errors:
        print("PARSER ERROR:", error)

    print("\nCHECKS PASSED:", passed_count)
    print("CHECKS FAILED:", len(checks) - passed_count)

    print("\nPROMPT SHA256:", prompt_fingerprint)
    print("DATASET SHA256:", dataset_fingerprint)

    print("\nAPI CALLS: NONE")
    print("DATABASE RECORDS MODIFIED: NO")
    print("CHECKPOINT FILE WRITTEN: NO")

    print("=" * 75)

    if passed_count != len(checks):
        raise AssertionError(
            "V5 offline validation failed."
        )

    print("V5 OFFLINE VALIDATION: PASS")

# ------------------------------------------------------------
# 14. LIVE API CASE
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
        "actual_all_requirements_met": result["all_requirements_met"],
        "actual_any_exclusion_applies": result["any_exclusion_applies"],

        "requirement_results": result["requirement_results"],
        "exclusion_results": result["exclusion_results"],

        "reason": result["reason"]
    }


# ------------------------------------------------------------
# 15. LIVE API BENCHMARK
# ------------------------------------------------------------

# ------------------------------------------------------------
# 15. LIVE API BENCHMARK
# ------------------------------------------------------------

def run_api_benchmark():

    from openrouter import OpenRouter

    print("=" * 75)
    print("WORKMATE AI - V6 SEMANTIC BENCHMARK V5")
    print("LIVE API MODE")
    print("=" * 75)

    print("Model:", evaluator.MODEL_NAME)
    print("Benchmark:", BENCHMARK_VERSION)
    print("Prompt version:", PROMPT_VERSION)
    print("Test cases:", len(TEST_CASES))
    print("Checkpoint:", CHECKPOINT_FILE)

    checkpoint = load_checkpoint()

    pending_cases = [
        test
        for test in TEST_CASES
        if (
            test["id"] not in checkpoint["results"]
            or checkpoint["results"][test["id"]].get("status") != "completed"
            or checkpoint["results"][test["id"]].get("passed") is not True
        )
    ]

    print(
        "\nPreviously completed:",
        len(TEST_CASES) - len(pending_cases)
    )

    print(
        "Pending API evaluations:",
        len(pending_cases)
    )

    if not pending_cases:
        print("\nAll cases already have completed results.")
        return

    api_key = evaluator.get_api_key()

    # Preserve the original production evaluator settings.

    original_retry_count = evaluator.MAX_CRITERION_RETRIES

    original_prompt_builder = evaluator.build_v6_criterion_prompt

    try:

        # Use the independent V5 prompt only during this benchmark.

        evaluator.build_v6_criterion_prompt = (
            build_v5_criterion_prompt
        )

        # Avoid repeated API submissions after failures.

        evaluator.MAX_CRITERION_RETRIES = 0

        print("\nV5 prompt substitution: ACTIVE")
        print("Production parser: UNCHANGED")
        print("Production validators: UNCHANGED")
        print("Python scoring: UNCHANGED")

        with OpenRouter(api_key=api_key) as client:

            for test in pending_cases:

                print("\n" + "=" * 75)
                print("CASE:", test["id"], "-", test["name"])
                print("=" * 75)

                print("\nEmployee answer:")
                print(test["answer"])

                stop_after_rate_limit = False

                try:

                    case_result = run_test_case(
                        client,
                        test
                    )

                    checkpoint["results"][test["id"]] = case_result

                    print(
                        "\nRESULT:",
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

                    # Detect rate-limit or quota errors.
                    # Stop only after the error is saved.

                    stop_after_rate_limit = is_rate_limit_error(
                        error
                    )

                    if stop_after_rate_limit:

                        print(
                            "\nRATE LIMIT / QUOTA ERROR DETECTED."
                        )

                        print(
                            "The benchmark will stop after saving "
                            "the current case."
                        )

                # Always save the current result before
                # deciding whether another API call is safe.

                save_checkpoint(checkpoint)

                print("\nCheckpoint saved.")

                if stop_after_rate_limit:

                    print(
                        "\nSTOPPING BENCHMARK: "
                        "API rate limit or quota exhaustion detected."
                    )

                    print(
                        "No further test cases will be submitted "
                        "during this run."
                    )

                    print(
                        "The failed case remains retryable "
                        "in a future run."
                    )

                    break

    finally:

        # Always restore production evaluator configuration,
        # including when an API request or client initialization fails.

        evaluator.build_v6_criterion_prompt = (
            original_prompt_builder
        )

        evaluator.MAX_CRITERION_RETRIES = (
            original_retry_count
        )

        print("\nV5 prompt substitution: RESTORED")
        print("Production retry configuration: RESTORED")

    # --------------------------------------------------------
    # Final summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("V6 SEMANTIC BENCHMARK V5 SUMMARY")
    print("=" * 75)

    passed = 0
    failed = 0
    errors = 0
    incomplete = 0

    for test in TEST_CASES:

        item = checkpoint["results"].get(test["id"])

        if item is None:
            incomplete += 1
            print(test["id"], "-", "NOT RUN")
            continue

        if item.get("status") == "error":
            errors += 1
            print(test["id"], "-", "ERROR")
            continue

        if item.get("passed"):
            passed += 1
            status = "PASS"
        else:
            failed += 1
            status = "FAIL"

        print(
            test["id"],
            "-",
            status,
            "-",
            test["name"]
        )

    print("\nPASSED:", passed)
    print("FAILED:", failed)
    print("ERRORS:", errors)
    print("INCOMPLETE:", incomplete)

    evaluated = passed + failed

    if evaluated:
        print(
            "ACCURACY:",
            f"{(passed / evaluated) * 100:.2f}%"
        )

    print("\nCheckpoint:", CHECKPOINT_FILE)
    print("=" * 75)

# ------------------------------------------------------------
# 16. ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":

    if "--run-api" in sys.argv:

        run_api_benchmark()

    else:

        run_offline_validation()
