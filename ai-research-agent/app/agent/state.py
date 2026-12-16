"""Shared LangGraph state."""
import operator
from typing import Annotated, TypedDict


class ResearchState(TypedDict, total=False):
    session_id: str
    query: str
    max_subquestions: int
    enable_critic: bool
    documents: list[dict]    # uploaded: {name, text}
    sub_questions: list[str]  # every sub-question so far
    pending: list[str]        # sub-questions to research in the current round
    sources: list[dict]       # {id, title, url, snippet, sub_question, type}
    findings: list[dict]      # {sub_question, summary}
    report: str
    critique: dict            # {approved, issues, follow_up_queries, will_revise}
    iteration: int            # number of critic-driven revision rounds done
    errors: Annotated[list[str], operator.add]
