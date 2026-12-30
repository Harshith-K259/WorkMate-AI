import re

def normalize_text(text):
    text = str(text).lower()
    text = text.replace("per calendar year", "per year")
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def check_fact_coverage(answer, expected_facts):
    normalized_answer = normalize_text(answer)

    matched = 0

    for fact in expected_facts:
        normalized_fact = normalize_text(fact)

        if normalized_fact and normalized_fact in normalized_answer:
            matched += 1

    return matched == len(expected_facts), matched, len(expected_facts)


answer = (
    "Yes. The handbook states in the new employee onboarding section "
    "that a new employee can ask their assigned mentorfor help "
    "understanding team processes, internal tools, and technical "
    "documentation (Page 3)."
)

result = check_fact_coverage(answer, ["assigned mentor"])

print("Fact coverage:", result)