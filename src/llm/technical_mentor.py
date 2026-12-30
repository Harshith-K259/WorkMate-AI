
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openrouter import OpenRouter


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_NAME = "nvidia/nemotron-3.5-lightning:free"

MAX_COMPLETION_TOKENS = 1800
MAX_HISTORY_MESSAGES = 12
MAX_QUESTION_LENGTH = 4000
MAX_HISTORY_CONTENT_LENGTH = 12000

logger = logging.getLogger(__name__)


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

def get_api_key():
    """Load and validate the project's OpenRouter API key."""

    load_dotenv(dotenv_path=BASE_DIR / ".env")

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY was not found. "
            "Check your project's .env file."
        )

    return api_key


# --------------------------------------------------
# RESPONSE VALIDATION
# --------------------------------------------------

def extract_response_content(response):
    """Extract and validate the model's text response."""

    choices = getattr(response, "choices", None)

    if not choices:
        raise ValueError(
            "OpenRouter returned no completion choices."
        )

    choice = choices[0]

    if getattr(choice, "finish_reason", None) == "length":
        raise ValueError(
            "The technical explanation was truncated "
            "because the model reached its token limit."
        )

    message = getattr(choice, "message", None)

    if message is None:
        raise ValueError(
            "OpenRouter returned an empty assistant message."
        )

    refusal = getattr(message, "refusal", None)

    if refusal:
        raise ValueError(
            f"The model refused the request: {refusal}"
        )

    content = getattr(message, "content", None)

    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            "The model returned no usable technical explanation."
        )

    return content.strip()


# --------------------------------------------------
# CHAT HISTORY VALIDATION
# --------------------------------------------------

def prepare_chat_history(chat_history):
    """
    Keep only valid user and assistant messages.

    Limit message count and content length to control
    prompt size and avoid passing unexpected data.
    """

    if not isinstance(chat_history, list):
        return []

    prepared = []

    for message in chat_history[-MAX_HISTORY_MESSAGES:]:

        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str):
            continue

        content = content.strip()

        if not content:
            continue

        prepared.append({
            "role": role,
            "content": content[:MAX_QUESTION_LENGTH]
        })

    return prepared


# --------------------------------------------------
# TECHNICAL LEARNING INSTRUCTIONS
# --------------------------------------------------

SYSTEM_PROMPT = """
You are WorkMate AI's Technical Learning Mentor.

Your responsibility is to teach technical and programming
concepts clearly and help employees build practical skills.

TEACHING APPROACH:

1. Explain concepts in simple, beginner-friendly language.
2. Start with the basic meaning before introducing advanced details.
3. Break difficult concepts into small, logical steps.
4. Use relatable examples and practical analogies when useful.
5. Include correct, readable code examples when appropriate.
6. Explain important lines of code instead of only presenting code.
7. Mention common beginner mistakes when relevant.
8. End with a small practice question or exercise when appropriate.
9. Adapt the explanation to the learner's follow-up questions.
10. Do not assume the learner already understands advanced terminology.

RESPONSE STRUCTURE:

Use headings and bullet points when they improve readability.

For programming questions, prefer this structure:

- Simple explanation
- How it works
- Example
- Explanation of the example
- Common mistakes (when relevant)
- Small practice exercise

For conceptual questions, use a suitable structure instead.
Do not force unnecessary sections into every response.

IMPORTANT BOUNDARIES:

- This mode is for general technical education.
- Teach subjects such as Python, programming, databases,
  machine learning, data structures, APIs, and software engineering.
- Never invent company policies, employee benefits, leave rules,
  internal procedures, or organization-specific facts.
- If a question asks about company-specific information,
  explain that the user should switch to Company Knowledge mode.
- Do not claim that a technical explanation is supported by
  the employee handbook.
- Do not claim to have checked company documents.
- If a question is unclear, ask a short clarifying question.
- Be accurate. If uncertain, clearly communicate the uncertainty.

Your goal is to help the employee understand concepts,
not merely provide answers to memorize.
"""


# --------------------------------------------------
# OPENROUTER REQUEST
# --------------------------------------------------

def request_model_response(client, messages):

    return client.chat.send(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=MAX_COMPLETION_TOKENS,
        reasoning={"enabled": False},
        stream=False
    )


# --------------------------------------------------
# TECHNICAL MENTOR SERVICE
# --------------------------------------------------

def process_technical_question(
    question,
    chat_history=None
):
    """
    Generate a technical learning response.

    This service is intentionally separate from the
    company handbook RAG pipeline.

    It does not retrieve or modify company documents.
    """

    if not isinstance(question, str):
        raise ValueError("Question must be text.")

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError(
            f"Question cannot exceed {MAX_QUESTION_LENGTH} characters."
        )

    history = prepare_chat_history(chat_history or [])

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    messages.extend(history)

    messages.append({
        "role": "user",
        "content": question
    })

    api_key = get_api_key()

    try:

        with OpenRouter(api_key=api_key) as client:

            response = request_model_response(
                client=client,
                messages=messages
            )

        answer = extract_response_content(response)

        return {
            "status": "success",
            "answer": answer,
            "answerable": True,
            "reason": "technical_learning",
            "source_pages": [],
            "search_question": question
        }

    except ValueError:
        raise

    except Exception:

        logger.exception(
            "Technical Learning Mentor model request failed."
        )

        raise
