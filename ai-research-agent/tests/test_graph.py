
"""End-to-end graph tests with fake LLM, search and vector store."""
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.agent import nodes
from app.agent.graph import build_graph
from app.models import Critique, Plan


class FakeStore:
    def __init__(self):
        self.docs = []

    def add_documents(self, chunks):
        self.docs += chunks

    def similarity_search(self, query, k=4):
        return self.docs[:k] or [
            Document(page_content="x", metadata={"source_id": 1})
        ]


class FakeLLM:
    def __init__(self):
        self.critic_calls = 0

    def with_structured_output(self, schema, **kw):
        outer = self

        class S:
            def invoke(self, msgs):
                if schema is Plan:
                    return Plan(sub_questions=["What is X?", "Why Y?"])
                outer.critic_calls += 1
                if outer.critic_calls == 1:
                    return Critique(
                        approved=False,
                        issues=["Missing costs"],
                        follow_up_queries=["cost of X"],
                    )
                return Critique(approved=True)

        return S()

    def invoke(self, msgs):
        return AIMessage(
            content="## Executive Summary\nFact [S1] and a made-up claim [S99]."
        )


def _patch(monkeypatch, fake):
    store = FakeStore()
    monkeypatch.setattr(nodes, "get_llm", lambda *a, **k: fake)
    monkeypatch.setattr(nodes, "get_store", lambda sid: store)
    monkeypatch.setattr(
        nodes,
        "web_search",
        lambda q, n=None: [
            {
                "title": f"T {q}",
                "url": f"https://ex.com/{q.replace(' ', '-')}",
                "snippet": "snippet " * 20,
            }
        ],
    )
    monkeypatch.setattr(
        nodes,
        "fetch_many",
        lambda urls: {u: "page text " * 30 for u in urls},
    )


def _run(enable_critic, documents):
    graph = build_graph()
    init = {
        "session_id": "t",
        "query": "Test topic",
        "max_subquestions": 2,
        "enable_critic": enable_critic,
        "documents": documents,
        "iteration": 0,
    }
    return graph.invoke(init, {"configurable": {"thread_id": "t"}})


def test_full_pipeline_with_critic_loop_and_documents(monkeypatch):
    _patch(monkeypatch, FakeLLM())
    out = _run(
        True,
        [{"name": "notes.txt", "text": "Internal notes about topic X " * 5}],
    )

    assert out["iteration"] == 1
    assert len(out["sub_questions"]) == 3
    assert "cost of X" in out["sub_questions"]
    assert out["critique"]["approved"] is True
    assert out["sources"][0]["type"] == "document"
    assert "[S99]" not in out["report"]
    assert "[S1]" in out["report"]
    assert "notes.txt (uploaded document)" in out["report"]


def test_critic_disabled_skips_review(monkeypatch):
    fake = FakeLLM()
    _patch(monkeypatch, fake)

    out = _run(False, [])

    assert fake.critic_calls == 0
    assert "critique" not in out


def test_critic_failure_does_not_break_report(monkeypatch):
    fake = FakeLLM()
    _patch(monkeypatch, fake)

    fake.with_structured_output = lambda schema, **kw: (
        FakeLLM.with_structured_output(fake, schema)
        if schema is Plan
        else type(
            "B",
            (),
            {
                "invoke": lambda self, m: (
                    _ for _ in ()
                ).throw(RuntimeError("boom"))
            },
        )()
    )

    out = _run(True, [])

    assert out["critique"]["approved"] is True
    assert out["report"]


def test_plan_failure_falls_back_to_original_query(monkeypatch):
    class BrokenPlanner:
        def invoke(self, messages):
            raise RuntimeError("LLM unavailable")

    class BrokenLLM:
        def with_structured_output(self, schema, **kwargs):
            return BrokenPlanner()

    monkeypatch.setattr(
        nodes,
        "get_llm",
        lambda *a, **k: BrokenLLM(),
    )

    state = {
        "query": "Test original query",
        "max_subquestions": 2,
        "documents": [],
    }

    out = nodes.plan_node(state)

    assert out["sub_questions"] == ["Test original query"]
    assert out["pending"] == ["Test original query"]
    assert out["iteration"] == 0
    assert "Research planning failed" in out["errors"][0]


def test_analyze_failure_is_handled_safely(monkeypatch):
    class BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("LLM unavailable")

    store = FakeStore()

    monkeypatch.setattr(nodes, "get_store", lambda sid: store)
    monkeypatch.setattr(
        nodes,
        "retrieve",
        lambda store, query: [
            Document(
                page_content="Some research evidence.",
                metadata={"source_id": 1},
            )
        ],
    )
    monkeypatch.setattr(
        nodes,
        "get_llm",
        lambda *a, **k: BrokenLLM(),
    )

    state = {
        "session_id": "test-session",
        "pending": ["What is X?"],
        "sub_questions": ["What is X?"],
        "findings": [],
    }

    out = nodes.analyze_node(state)

    assert len(out["findings"]) == 1
    assert out["findings"][0]["sub_question"] == "What is X?"
    assert "internal processing error" in out["findings"][0]["summary"]
    assert "Analysis failed" in out["errors"][0]


def test_routers():
    assert nodes.route_after_critic(
        {"critique": {"will_revise": True}}
    ) == "refine"

    assert nodes.route_after_critic(
        {"critique": {"will_revise": False}}
    ) == "end"

    assert nodes.route_after_report(
        {"enable_critic": True}
    ) == "critic"
