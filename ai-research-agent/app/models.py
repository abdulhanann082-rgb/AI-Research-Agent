"""Pydantic schemas shared by the agent and the API."""
from pydantic import BaseModel, Field


class Plan(BaseModel):
    """Structured output of the planning step."""

    sub_questions: list[str] = Field(
        description="Focused, independently searchable research sub-questions."
    )


class Critique(BaseModel):
    """Structured output of the critic (reviewer) agent."""

    approved: bool = Field(description="True only if the report is well supported and reasonably complete.")
    issues: list[str] = Field(default_factory=list, description="Up to 3 concrete problems found.")
    follow_up_queries: list[str] = Field(
        default_factory=list, description="Up to 3 short web-search queries that would fill the gaps."
    )


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
