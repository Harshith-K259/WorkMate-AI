import src.learning.practice_evaluator as evaluator


QUESTION = (
    "A dataset contains a 'Country' column with values "
    "'USA', 'Canada', and 'UK'. Which encoding method would "
    "you use to represent this data for a machine learning "
    "model, and why?"
)

EMPLOYEE_ANSWER = (
    "I'd use One-Hot Encoding for 'Country', creating separate "
    "binary columns for USA, Canada, and UK—though label "
    "encoding is sometimes used for tree models."
)

EXPECTED_ANSWER = (
    "One-Hot Encoding is appropriate because Country is a "
    "categorical feature without a mathematical order. It "
    "creates separate binary columns for each country, "
    "preventing the model from incorrectly assuming that "
    "one country is greater than another."
)

CRITERIA = [
    {
        "criterion_id": "essential_1",
        "category": "essential",
        "concept": (
            "Identifies One-Hot Encoding as appropriate "
            "for nominal categorical data."
        ),
        "maximum_marks": 50,
        "criterion_version": "V6",
        "required_evidence": [
            (
                "States that One-Hot Encoding is used for "
                "categories without order and explains it "
                "avoids implying order."
            )
        ],
        "excludes": [
            "Uses Label Encoding and claims it is sufficient "
            "for all categories."
        ]
    },
    {
        "criterion_id": "essential_2",
        "category": "essential",
        "concept": (
            "Explains the risk of implying order in encoding."
        ),
        "maximum_marks": 50,
        "criterion_version": "V6",
        "required_evidence": [
            (
                "Identifies that assigning numbers such as "
                "1, 2, and 3 might make the model think one "
                "category is numerically larger than another."
            )
        ],
        "excludes": [
            "Only names the encoding method without explaining "
            "the risk of order."
        ]
    }
]


def build_attempt():
    return {
        "employee_answer": EMPLOYEE_ANSWER,
        "rubric": {
            "question": QUESTION,
            "expected_answer": EXPECTED_ANSWER,
            "common_misconceptions": [
                "Label Encoding is always better than One-Hot Encoding."
            ]
        }
    }


def test_country_encoding_regression_answer_is_preserved():
    attempt = build_attempt()

    assert attempt["employee_answer"] == EMPLOYEE_ANSWER
    assert len(CRITERIA) == 2


def test_compound_evidence_rule_is_present_in_v6_prompt():
    attempt = build_attempt()

    prompt = evaluator.build_v6_criterion_prompt(
        attempt,
        CRITERIA[0]
    )

    assert "compound" in prompt.lower()
    assert "every necessary component" in prompt.lower()
    assert "partial evidence" in prompt.lower()


def test_country_encoding_example_is_present_in_v6_prompt():
    attempt = build_attempt()

    prompt = evaluator.build_v6_criterion_prompt(
        attempt,
        CRITERIA[0]
    )

    assert "One-Hot Encoding" in prompt
    assert "nominal" in prompt.lower()
    assert "artificial numerical ordering" in prompt.lower()


def test_second_criterion_requires_explanation_of_numeric_order():
    attempt = build_attempt()

    prompt = evaluator.build_v6_criterion_prompt(
        attempt,
        CRITERIA[1]
    )

    assert "assigning numbers" in prompt.lower()
    assert "every necessary component" in prompt.lower()
