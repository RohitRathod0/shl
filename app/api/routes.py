"""
app/api/routes.py - FastAPI route definitions.

Phase 2: POST /chat is now fully implemented via the LangGraph agent.
Phase 1: GET /health remains unchanged.

Route design principles:
  - Routes stay thin: no business logic here, only validation + delegation
  - All errors return HTTP 200 with a valid ChatResponse schema
  - asyncio.TimeoutError is caught and returned as a valid ChatResponse
"""

import asyncio
import traceback

import structlog
from fastapi import APIRouter

from agent.graph import run_agent
from app.config import get_settings
from app.models import ChatRequest, ChatResponse, HealthResponse, Recommendation

router = APIRouter()
logger = structlog.get_logger(__name__)

_TIMEOUT_REPLY = "The request took too long to process. Please try again."
_ERROR_REPLY = "An internal error occurred. Please try again."


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=200,
    summary="Health check",
    description="Returns `{status: ok}` if the service is running. Always < 100 ms.",
    tags=["ops"],
)
def health_check() -> HealthResponse:
    """Return a simple liveness signal."""
    return HealthResponse(status="ok")


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=200,
    summary="Conversational SHL assessment recommender",
    description=(
        "Multi-turn conversational endpoint powered by a LangGraph agent backed "
        "by Gemini 2.5 Flash. Pass the full conversation history on every call - "
        "the API is stateless."
    ),
    tags=["chat"],
)
async def chat(request: ChatRequest) -> ChatResponse:
    """Invoke the LangGraph agent and return a schema-valid ChatResponse."""
    settings = get_settings()
    total_timeout = float(settings.llm_timeout_seconds) + 2.0

    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    try:
        result = await asyncio.wait_for(run_agent(messages), timeout=total_timeout)

        recs = []
        for r in result.get("recommendations", []):
            try:
                recs.append(
                    Recommendation(
                        name=r["name"],
                        url=r["url"],
                        test_type=r.get("test_type", ""),
                    )
                )
            except Exception as rec_err:  # noqa: BLE001
                logger.warning(
                    "Skipping malformed recommendation",
                    error=str(rec_err),
                    rec=r,
                )

        return ChatResponse(
            reply=result.get("reply", _ERROR_REPLY),
            recommendations=recs,
            end_of_conversation=bool(result.get("end_of_conversation", False)),
        )

    except asyncio.TimeoutError:
        logger.error("Agent graph timed out", timeout=total_timeout)
        return ChatResponse(
            reply=_TIMEOUT_REPLY,
            recommendations=[],
            end_of_conversation=False,
        )

    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Agent graph raised unexpected exception",
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        return ChatResponse(
            reply=_ERROR_REPLY,
            recommendations=[],
            end_of_conversation=False,
        )
