
import logging
from typing import Literal

from fastapi import FastAPI, HTTPException, Path as APIPath
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.llm.rag_service import process_question
from src.llm.technical_mentor import process_technical_question

from src.api.conversation_routes import router as conversation_router

from src.learning.objective_activity_service import (
    generate_objective_learning_activity
)

from src.learning.learning_path_generator import (
    generate_learning_path
)

from src.learning.learning_activity_generator import (
    generate_employee_learning_activities,
    retrieve_employee_activity_history,
    retrieve_saved_activity
)

from src.learning.practice_manager import (
    submit_practice_answer,
    get_practice_attempt,
    get_activity_practice_attempts,
    get_employee_practice_history,
    get_practice_summary,
    normalize_feedback_for_display
)

from src.learning.practice_evaluator import (
    evaluate_practice_attempt
)

from src.learning.objective_completion_service import (
    complete_objective_from_activity
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


app = FastAPI(
    title="WorkMate AI API",
    description="Backend API for the WorkMate AI employee mentoring system.",
    version="1.0.0"
)
app.include_router(conversation_router)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

    chat_history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=30
    )


class ChatResponse(BaseModel):
    status: str
    answer: str
    answerable: bool | None
    reason: str
    source_pages: list[int]
    search_question: str


class PracticeAnswerRequest(BaseModel):
    question_index: int = Field(ge=1)
    answer: str = Field(min_length=1, max_length=10000)


# --------------------------------------------------
# RESPONSE HELPERS
# --------------------------------------------------

def safe_activity_response(activity_record):
    """
    Remove answer keys and private V6 rubric information
    before returning an activity to the frontend.

    The original database record remains unchanged.
    """

    if not isinstance(activity_record, dict):
        return activity_record

    result = dict(activity_record)

    activity = result.get("activity")

    if not isinstance(activity, dict):
        return result

    safe_activity = dict(activity)

    questions = safe_activity.get("practice_questions")

    if isinstance(questions, list):

        safe_questions = []

        for question in questions:

            if isinstance(question, dict):

                safe_questions.append({
                    "question": question.get("question", "")
                })

            elif isinstance(question, str):

                safe_questions.append(question)

        safe_activity["practice_questions"] = safe_questions

    result["activity"] = safe_activity

    return result


def normalize_attempt_response(attempt):
    """
    Convert stored feedback into a frontend-friendly format.
    Supports both legacy text and structured V6 feedback.
    """

    if attempt is None:
        return None

    result = dict(attempt)

    if "feedback" in result:
        result["feedback"] = normalize_feedback_for_display(
            result["feedback"]
        )

    return result


def handle_value_error(error):
    """
    Convert existing backend validation errors into HTTP errors.
    """

    message = str(error)

    not_found_messages = (
        "was not found",
        "does not exist",
        "could not retrieve"
    )

    status_code = (
        404
        if any(
            phrase in message.lower()
            for phrase in not_found_messages
        )
        else 400
    )

    raise HTTPException(
        status_code=status_code,
        detail=message
    ) from error


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health_check():

    return {
        "status": "success",
        "message": "WorkMate AI backend is running."
    }


# --------------------------------------------------
# AI MENTOR
# --------------------------------------------------

@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    chat_history = [
        message.model_dump()
        for message in request.chat_history
    ]

    try:

        return process_question(
            question=question,
            chat_history=chat_history
        )

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception("AI Mentor request failed.")

        raise HTTPException(
            status_code=500,
            detail="The AI Mentor encountered an unexpected error."
        )


# --------------------------------------------------
# PERSONALIZED LEARNING PATH
# --------------------------------------------------

@app.get("/api/employees/{employee_id}/learning-path")
def get_learning_path(
    employee_id: int = APIPath(
        ...,
        ge=1,
        description="Unique employee ID."
    )
):

    try:

        report = generate_learning_path(
            employee_id=employee_id
        )

        return {
            "status": "success",
            "data": report
        }

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Learning path retrieval failed for employee %s.",
            employee_id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate the employee learning path."
        )


# --------------------------------------------------
# LIST EMPLOYEE LEARNING ACTIVITIES
# --------------------------------------------------

@app.get("/api/employees/{employee_id}/activities")
def get_employee_activities(
    employee_id: int = APIPath(..., ge=1)
):

    try:

        activities = retrieve_employee_activity_history(
            employee_id=employee_id
        )

        return {
            "status": "success",
            "total_activities": len(activities),
            "activities": activities
        }

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Activity history retrieval failed for employee %s.",
            employee_id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve learning activities."
        )


# --------------------------------------------------
# GENERATE EMPLOYEE LEARNING ACTIVITIES
# --------------------------------------------------

@app.post("/api/employees/{employee_id}/activities/generate")
def generate_employee_activities(
    employee_id: int = APIPath(..., ge=1)
):

    try:

        report = generate_employee_learning_activities(
            employee_id=employee_id
        )

        safe_results = []

        for item in report["learning_activities"]:

            safe_results.append(
                safe_activity_response(item)
            )

        report["learning_activities"] = safe_results

        return {
            "status": "success",
            "data": report
        }

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Activity generation failed for employee %s.",
            employee_id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate learning activities."
        )


# --------------------------------------------------
# GENERATE ONE OBJECTIVE-SPECIFIC LEARNING ACTIVITY
# --------------------------------------------------

@app.post(
    "/api/employees/{employee_id}/objectives/{objective_id}/activities/generate"
)
def generate_objective_activity(
    employee_id: int = APIPath(..., ge=1),
    objective_id: int = APIPath(..., ge=1)
):
    try:
        result = generate_objective_learning_activity(
            employee_id=employee_id,
            objective_id=objective_id
        )

        return {
            "status": "success",
            "data": safe_activity_response(result)
        }

    except ValueError as error:
        handle_value_error(error)

    except Exception:
        logger.exception(
            "Objective activity generation failed for employee %s, objective %s.",
            employee_id,
            objective_id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate the requested learning activity."
        )


# --------------------------------------------------
# RETRIEVE ONE LEARNING ACTIVITY
# --------------------------------------------------

@app.get(
    "/api/employees/{employee_id}/activities/{activity_id}"
)
def get_employee_activity(
    employee_id: int = APIPath(..., ge=1),
    activity_id: int = APIPath(..., ge=1)
):

    try:

        activity = retrieve_saved_activity(
            activity_id=activity_id,
            employee_id=employee_id
        )

        if activity is None:

            raise HTTPException(
                status_code=404,
                detail="Learning activity was not found."
            )

        return {
            "status": "success",
            "data": safe_activity_response(activity)
        }

    except HTTPException:

        raise

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Activity retrieval failed. Employee: %s, Activity: %s",
            employee_id,
            activity_id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve the learning activity."
        )


# --------------------------------------------------
# SUBMIT PRACTICE ANSWER
# --------------------------------------------------

@app.post(
    "/api/employees/{employee_id}/activities/{activity_id}/answers"
)
def submit_answer(
    request: PracticeAnswerRequest,
    employee_id: int = APIPath(..., ge=1),
    activity_id: int = APIPath(..., ge=1)
):

    try:

        attempt = submit_practice_answer(
            employee_id=employee_id,
            activity_id=activity_id,
            question_index=request.question_index,
            employee_answer=request.answer
        )

        return {
            "status": "success",
            "message": "Your answer was saved successfully.",
            "data": normalize_attempt_response(attempt)
        }

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Practice answer submission failed. "
            "Employee: %s, Activity: %s",
            employee_id,
            activity_id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to save the practice answer."
        )


# --------------------------------------------------
# RETRIEVE ATTEMPTS FOR ONE ACTIVITY
# --------------------------------------------------

@app.get(
    "/api/employees/{employee_id}/activities/{activity_id}/attempts"
)
def get_activity_attempts(
    employee_id: int = APIPath(..., ge=1),
    activity_id: int = APIPath(..., ge=1)
):

    try:

        attempts = get_activity_practice_attempts(
            activity_id=activity_id,
            employee_id=employee_id
        )

        return {
            "status": "success",
            "total_attempts": len(attempts),
            "attempts": [
                normalize_attempt_response(item)
                for item in attempts
            ]
        }

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Activity practice history retrieval failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve practice attempts."
        )


# --------------------------------------------------
# EVALUATE PRACTICE ATTEMPT USING V6
# --------------------------------------------------

@app.post(
    "/api/employees/{employee_id}/practice-attempts/{attempt_id}/evaluate"
)
def evaluate_attempt(
    employee_id: int = APIPath(..., ge=1),
    attempt_id: int = APIPath(..., ge=1)
):

    try:

        result = evaluate_practice_attempt(
            attempt_id=attempt_id,
            employee_id=employee_id
        )

        return {
            "status": "success",
            "message": "Practice evaluation completed.",
            "data": normalize_attempt_response(result)
        }

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "V6 evaluation failed. Employee: %s, Attempt: %s",
            employee_id,
            attempt_id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to evaluate the practice attempt."
        )


# --------------------------------------------------
# COMPLETE LEARNING OBJECTIVE AFTER PRACTICE
# --------------------------------------------------

@app.post(
    "/api/employees/{employee_id}/activities/{activity_id}/complete"
)
def complete_activity_objective(
    employee_id: int = APIPath(..., ge=1),
    activity_id: int = APIPath(..., ge=1)
):

    try:

        result = complete_objective_from_activity(
            employee_id=employee_id,
            activity_id=activity_id
        )

        return {
            "status": "success" if result["success"] else "incomplete",
            "message": result["message"],
            "data": result
        }

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Learning objective completion failed. "
            "Employee: %s, Activity: %s",
            employee_id,
            activity_id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to complete the learning objective."
        )

# RETRIEVE ONE PRACTICE ATTEMPT
# --------------------------------------------------

@app.get(
    "/api/employees/{employee_id}/practice-attempts/{attempt_id}"
)
def get_employee_practice_attempt(
    employee_id: int = APIPath(..., ge=1),
    attempt_id: int = APIPath(..., ge=1)
):

    try:

        attempt = get_practice_attempt(
            attempt_id=attempt_id,
            employee_id=employee_id
        )

        if attempt is None:

            raise HTTPException(
                status_code=404,
                detail="Practice attempt was not found."
            )

        return {
            "status": "success",
            "data": normalize_attempt_response(attempt)
        }

    except HTTPException:

        raise

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Practice attempt retrieval failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve the practice attempt."
        )


# --------------------------------------------------
# EMPLOYEE PRACTICE HISTORY
# --------------------------------------------------

@app.get("/api/employees/{employee_id}/practice-history")
def get_employee_history(
    employee_id: int = APIPath(..., ge=1)
):

    try:

        history = get_employee_practice_history(
            employee_id=employee_id
        )

        return {
            "status": "success",
            "total_attempts": len(history),
            "history": [
                normalize_attempt_response(item)
                for item in history
            ]
        }

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Employee practice history retrieval failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve practice history."
        )


# --------------------------------------------------
# EMPLOYEE PRACTICE SUMMARY
# --------------------------------------------------

@app.get("/api/employees/{employee_id}/practice-summary")
def get_employee_practice_summary(
    employee_id: int = APIPath(..., ge=1)
):

    try:

        summary = get_practice_summary(
            employee_id=employee_id
        )

        return {
            "status": "success",
            "data": summary
        }

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Practice summary retrieval failed for employee %s.",
            employee_id
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve practice summary."
        )

# --------------------------------------------------
# TECHNICAL LEARNING MENTOR
# --------------------------------------------------

@app.post("/api/technical-mentor", response_model=ChatResponse)
def technical_mentor(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    chat_history = [
        message.model_dump()
        for message in request.chat_history
    ]

    try:

        return process_technical_question(
            question=question,
            chat_history=chat_history
        )

    except ValueError as error:

        handle_value_error(error)

    except Exception:

        logger.exception(
            "Technical Learning Mentor request failed."
        )

        raise HTTPException(
            status_code=500,
            detail="The Technical Learning Mentor encountered an unexpected error."
        )
# --------------------------------------------------
# ROOT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "message": "Welcome to the WorkMate AI API.",
        "documentation": "/docs"
    }




