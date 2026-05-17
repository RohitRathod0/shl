"""
Pydantic request and response models for the FastAPI layer.

These models define the exact API contract exposed by `/chat` and `/health`.
Field names, types, and nullability must match the assignment spec because
an automated evaluator checks the JSON structure on every response.
"""

from typing import Literal

from pydantic import BaseModel, field_validator


class Message(BaseModel):
    """A single turn in the conversation."""

    role: Literal["user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def content_must_not_be_empty(cls, v: str) -> str:
        """Reject blank message content."""
        if not v.strip():
            raise ValueError("Message content must not be empty.")
        return v


class ChatRequest(BaseModel):
    """Incoming request body for POST /chat."""

    messages: list[Message]

    @field_validator("messages")
    @classmethod
    def validate_messages(cls, v: list[Message]) -> list[Message]:
        """Enforce assignment turn-cap and ordering rules."""
        if not v:
            raise ValueError("messages must not be empty.")
        if len(v) > 8:
            raise ValueError("messages must not exceed 8 total turns.")
        if v[0].role != "user":
            raise ValueError("The first message must have role='user'.")
        return v


class Recommendation(BaseModel):
    """A single assessment recommendation returned in a chat response."""

    name: str
    url: str
    test_type: str

    @field_validator("url")
    @classmethod
    def url_must_be_shl(cls, v: str) -> str:
        """Enforce that the URL belongs to the SHL catalog domain."""
        if not v.startswith("https://www.shl.com/"):
            raise ValueError(
                f"Recommendation URL must point to the SHL catalog, got: {v!r}"
            )
        return v


class ChatResponse(BaseModel):
    """Response body returned by POST /chat."""

    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


class HealthResponse(BaseModel):
    """Response body returned by GET /health."""

    status: Literal["ok"]
