
"""LangGraph nodes.

START -> ingest -> plan -> research -> analyze -> write_report -> [critic -> refine -> research ...] -> END
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent import prompts
from app.agent.state import ResearchState
from app.config import settings
from app.llm import get_llm
from app.models import Critique, Plan
from app.rag.vector_store import add_document, format_context, get_store, retrieve
from app.reports.formatter import assemble_report, strip_invalid_citations
from app.tools.scraper import fetch_many
from app.tools.search import web_search

log = logging.getLogger(__name__)


def ingest_node(state: ResearchState) -> dict:
    """Index user-uploaded documents as first-class sources."""
    docs = state.get("documents") or []
    if not docs:
        return {}

    store = get_store(state["session_id"])
    sources = list(state.get("sources", []))
    errors: list[str] = []

    for d in docs:
        sid = len(sources) + 1
        url = f"uploaded:{d['name']}"

        try:
            add_document(
                store,
                d["text"],
                {"source_id": sid, "url": url, "title": d["name"]},
            )
        except Exception:
            log.exception("Could not index uploaded document: %s", d["name"])
            errors.append(f"Could not index uploaded document: {d['name']}")
            continue

        sources.append(
            {
                "id": sid,
                "title": d["name"],
                "url": url,
                "snippet": d["text"][:300],
                "sub_question": "",
                "type": "document",
            }
        )

    return {"sources": sources, "errors": errors}


def plan_node(state: ResearchState) -> dict:
    """Create research sub-questions, falling back to the original query on failure."""
    n = state.get("max_subquestions") or settings.max_subquestions
    extra = ""
    docs = state.get("documents") or []

    if docs:
        extra = (
            "\n\nThe user also uploaded these documents "
            "(treat them as primary sources):\n"
            + "\n".join(f"- {d['name']}: {d['text'][:400]}" for d in docs)
        )

    try:
        planner = get_llm().with_structured_output(
            Plan,
            method="function_calling",
        )
        plan = planner.invoke(
            [
                SystemMessage(content=prompts.PLAN_SYSTEM.format(n=n)),
                HumanMessage(content=state["query"] + extra),
            ]
        )

        subs = [
            s.strip()
            for s in plan.sub_questions
            if s.strip()
        ][:n]

        if not subs:
            subs = [state["query"]]

        return {
            "sub_questions": subs,
            "pending": subs,
            "iteration": 0,
        }

    except Exception:
        log.exception("Research planning failed; using original query.")

        return {
            "sub_questions": [state["query"]],
            "pending": [state["query"]],
            "iteration": 0,
            "errors": ["Research planning failed. The original query will be used."],
        }


def research_node(state: ResearchState) -> dict:
    """Search each pending sub-question, scrape pages, index text into the vector store."""
    store = get_store(state["session_id"])
    sources = list(state.get("sources", []))
    known = {s["url"] for s in sources}
    errors: list[str] = []

    for sq in state.get("pending") or state["sub_questions"]:
        try:
            results = web_search(sq)
        except Exception:
            log.exception("Search failed for a research sub-question.")
            errors.append("A search request failed.")
            continue

        pages = fetch_many([r["url"] for r in results])

        for r in results:
            if r["url"] in known:
                continue

            text = pages.get(r["url"]) or r["snippet"]
            if len(text) < 50:
                continue

            sid = len(sources) + 1

            try:
                add_document(
                    store,
                    text,
                    {"source_id": sid, "url": r["url"], "title": r["title"]},
                )
            except Exception:
                log.exception("Could not index research source.")
                errors.append("A research source could not be indexed.")
                continue

            known.add(r["url"])
            sources.append(
                {
                    "id": sid,
                    "title": r["title"],
                    "url": r["url"],
                    "snippet": r["snippet"][:300],
                    "sub_question": sq,
                    "type": "web",
                }
            )

    return {"sources": sources, "errors": errors}


def route_after_research(state: ResearchState) -> str:
    return "analyze" if state.get("sources") else "no_sources"


def no_sources_node(state: ResearchState) -> dict:
    msg = "No usable sources were found. Check your internet connection or search provider."
    return {
        "report": assemble_report(state["query"], f"## Result\n\n{msg}", []),
        "errors": [msg],
    }


def analyze_node(state: ResearchState) -> dict:
    """RAG: retrieve evidence per pending sub-question and summarize it with citations."""
    store = get_store(state["session_id"])
    findings = list(state.get("findings", []))
    errors: list[str] = []

    for sq in state.get("pending") or state["sub_questions"]:
        try:
            docs = retrieve(store, sq)

            if not docs:
                findings.append(
                    {
                        "sub_question": sq,
                        "summary": "No evidence found.",
                    }
                )
                continue

            llm = get_llm()
            resp = llm.invoke(
                [
                    SystemMessage(content=prompts.ANALYZE_SYSTEM),
                    HumanMessage(
                        content=(
                            f"Sub-question: {sq}\n\n"
                            f"Context:\n{format_context(docs)}"
                        )
                    ),
                ]
            )

            findings.append(
                {
                    "sub_question": sq,
                    "summary": resp.content,
                }
            )

        except Exception:
            log.exception("Analysis failed for a research sub-question.")
            findings.append(
                {
                    "sub_question": sq,
                    "summary": "Analysis could not be completed because of an internal processing error.",
                }
            )
            errors.append("Analysis failed for one research sub-question.")

    return {
        "findings": findings,
        "errors": errors,
    }


def report_node(state: ResearchState) -> dict:
    findings_text = "\n\n".join(
        f"### {f['sub_question']}\n{f['summary']}"
        for f in state["findings"]
    )

    request = f"Topic: {state['query']}\n\nFindings:\n{findings_text}"
    crit = state.get("critique") or {}

    if crit.get("issues") and not crit.get("approved"):
        request += (
            "\n\nReviewer feedback to address in this revision:\n"
            + "\n".join(f"- {i}" for i in crit["issues"])
        )

    resp = get_llm(0.3).invoke(
        [
            SystemMessage(content=prompts.REPORT_SYSTEM),
            HumanMessage(content=request),
        ]
    )

    body = strip_invalid_citations(
        resp.content,
        {s["id"] for s in state["sources"]},
    )

    return {
        "report": assemble_report(
            state["query"],
            body,
            state["sources"],
        )
    }


def route_after_report(state: ResearchState) -> str:
    return "critic" if state.get("enable_critic") else "end"


def critic_node(state: ResearchState) -> dict:
    """Reviewer agent: checks the report and may request another research round."""
    iteration = state.get("iteration", 0)
    errors: list[str] = []
    tags = ", ".join("S" + str(s["id"]) for s in state["sources"])

    try:
        reviewer = get_llm(0).with_structured_output(
            Critique,
            method="function_calling",
        )

        c = reviewer.invoke(
            [
                SystemMessage(content=prompts.CRITIC_SYSTEM),
                HumanMessage(
                    content=(
                        f"Topic: {state['query']}\n"
                        f"Valid source tags: {tags}\n\n"
                        f"REPORT:\n{state['report'][:10000]}"
                    )
                ),
            ]
        )

        approved = c.approved
        issues = [i for i in c.issues if i.strip()][:3]
        queries = [q for q in c.follow_up_queries if q.strip()][:3]

    except Exception:
        log.exception("Critic failed.")
        errors.append("Reviewer step skipped because of an internal processing error.")
        approved, issues, queries = True, [], []

    will_revise = (
        not approved
        and bool(queries)
        and iteration < settings.max_revisions
    )

    return {
        "critique": {
            "approved": approved,
            "issues": issues,
            "follow_up_queries": queries,
            "will_revise": will_revise,
        },
        "errors": errors,
    }


def route_after_critic(state: ResearchState) -> str:
    return "refine" if (state.get("critique") or {}).get("will_revise") else "end"


def refine_node(state: ResearchState) -> dict:
    """Turn the reviewer's gap queries into a new research round."""
    queries = [
        q.strip()
        for q in state["critique"]["follow_up_queries"]
        if q.strip()
    ]

    return {
        "sub_questions": state["sub_questions"] + queries,
        "pending": queries,
        "iteration": state.get("iteration", 0) + 1,
    }
