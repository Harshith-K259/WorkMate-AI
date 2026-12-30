"""API routes for persistent employee chat conversations."""

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, Field

from src.database.conversation_repository import (
    get_conversation,
    save_exchange,
)

logger = logging.getLogger(__name__)

router = APIRouter()

ConversationMode = Literal["company", "technical"]


class SaveExchangeRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=12000)
    metadata: dict = Field(default_factory=dict)


@router.get("/api/employees/{employee_id}/conversations/{mode}")
def retrieve_conversation(
    employee_id: int = Path(..., ge=1),
    mode: ConversationMode = Path(...)
):
    try:
        conversation = get_conversation(employee_id, mode)

        return {
            "status": "success",
            "data": conversation
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        logger.exception("Conversation retrieval failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve conversation history."
        )


@router.post("/api/employees/{employee_id}/conversations/{mode}/messages")
def persist_conversation_exchange(
    request: SaveExchangeRequest,
    employee_id: int = Path(..., ge=1),
    mode: ConversationMode = Path(...)
):
    try:
        conversation_id = save_exchange(
            employee_id=employee_id,
            mode=mode,
            question=request.question,
            answer=request.answer,
            metadata=request.metadata
        )

        return {
            "status": "success",
            "conversation_id": conversation_id
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        logger.exception("Conversation persistence failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to save conversation."
        )